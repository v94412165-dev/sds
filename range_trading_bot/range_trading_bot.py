import asyncio
import logging
import os
import pickle
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

import ccxt
import joblib
import numpy as np
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
import requests
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from telegram import Bot
from telegram.request import HTTPXRequest

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("RangeTradingBot")

load_dotenv()

# ------------------- 1. Конфигурация -------------------
class Config:
    # Telegram
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
    TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
    TELEGRAM_PROXY = os.getenv("TELEGRAM_PROXY")
    
    # Binance
    BINANCE_API_KEY = os.getenv("BINANCE_API_KEY")
    BINANCE_SECRET_KEY = os.getenv("BINANCE_SECRET_KEY")
    BINANCE_PROXY = os.getenv("BINANCE_PROXY")
    TESTNET = os.getenv("TESTNET", "True").lower() == "true"
    USE_PROXY = os.getenv("USE_PROXY", "true").lower() == "true"
    
    # Trading Parameters
    TIMEFRAMES = ['15m', '1h', '4h']  # 4h - старший фильтр
    TOP_PAIRS_LIMIT = 30
    MIN_VOLUME_USDT = 5_000_000
    MAX_OPEN_POSITIONS = 3
    CAPITAL_PER_TRADE = 100
    LEVERAGE = 5
    
    # Strategy Parameters
    ADX_THRESHOLD = 20
    RSI_OVERSOLD = 30
    RSI_OVERBOUGHT = 70
    MACD_FAST = 12
    MACD_SLOW = 26
    MACD_SIGNAL = 9
    ATR_MULTIPLIER_SL = 2.0
    ATR_MULTIPLIER_TP = 3.0
    
    # ML & Optimization
    MODEL_PATH = "ml_signal_filter.joblib"
    SCALER_PATH = "ml_scaler.joblib"
    RETRAIN_INTERVAL_HOURS = 4

# ------------------- 2. Рыночные данные и индикаторы -------------------
class MarketData:
    def __init__(self):
        # Базовая конфигурация CCTX
        exchange_opts = {
            'apiKey': Config.BINANCE_API_KEY,
            'secret': Config.BINANCE_SECRET_KEY,
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future',
                'fetchMarkets': ['linear'],
                'fetchCurrencies': False,
                'adjustForTimeDifference': True,
            }
        }
        
        # Настройка прокси, если требуется
        if Config.USE_PROXY and Config.BINANCE_PROXY:
            exchange_opts['proxies'] = {
                'http': Config.BINANCE_PROXY,
                'https': Config.BINANCE_PROXY,
            }
            logger.info(f"Using proxy for CCXT: {Config.BINANCE_PROXY}")
        
        self.exchange = ccxt.binance(exchange_opts)
        # Отключаем загрузку валют (вызывает /sapi/v1/capital/config/getall)
        self.exchange.has['fetchCurrencies'] = False
        
        if Config.TESTNET:
            self.exchange.set_sandbox_mode(True)
            logger.info("Binance Testnet mode ENABLED (Paper Trading)")
        else:
            logger.warning("LIVE TRADING MODE! Убедитесь, что это тестовый запуск.")
        
        self.analysis_candles: Dict[str, Dict[str, pd.DataFrame]] = {}
        self.chart_candles: Dict[str, Dict[str, pd.DataFrame]] = {}
        self.max_chart_candles = 500

    def fetch_top_pairs(self) -> List[str]:
        """Автоматический поиск топ-30 ликвидных фьючерсных пар."""
        try:
            tickers = self.exchange.fetch_tickers()
            usdt_pairs = []
            for symbol, ticker in tickers.items():
                if symbol.endswith('/USDT:USDT'):
                    vol = ticker.get('quoteVolume') or 0
                    if vol > Config.MIN_VOLUME_USDT:
                        usdt_pairs.append((symbol, vol))
            
            usdt_pairs.sort(key=lambda x: x[1], reverse=True)
            top_pairs = [p[0] for p in usdt_pairs[:Config.TOP_PAIRS_LIMIT]]
            logger.info(f"Найдено топ-{len(top_pairs)} ликвидных пар: {', '.join(top_pairs[:5])}...")
            return top_pairs
        except Exception as e:
            logger.error(f"Ошибка поиска топовых пар: {e}")
            return ['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT']

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
        """Загружает свечи с проверкой минимального лимита."""
        if limit <= 0:
            limit = 100
        try:
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            # Сохраняем в кеш для графиков
            pair_key = symbol.replace('/', '_').replace(':', '_')
            if pair_key not in self.chart_candles:
                self.chart_candles[pair_key] = {}
            self.chart_candles[pair_key][timeframe] = df.iloc[-self.max_chart_candles:]
            
            return df
        except Exception as e:
            logger.error(f"Ошибка загрузки OHLCV {symbol}: {e}")
            return pd.DataFrame()

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        
        df['rsi'] = ta.rsi(df['close'], length=14)
        df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14).fillna(0)
        
        macd_df = ta.macd(df['close'], fast=Config.MACD_FAST, slow=Config.MACD_SLOW, signal=Config.MACD_SIGNAL)
        if macd_df is not None:
            df['macd'] = macd_df['MACD_12_26_9']
            df['macd_signal'] = macd_df['MACDs_12_26_9']
            df['macd_histogram'] = macd_df['MACDh_12_26_9']
        else:
            df['macd'], df['macd_signal'], df['macd_histogram'] = 0, 0, 0
        
        adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
        if adx_df is not None:
            df['adx'] = adx_df['ADX_14']
            df['di_plus'] = adx_df['DMP_14']
            df['di_minus'] = adx_df['DMN_14']
        else:
            df['adx'], df['di_plus'], df['di_minus'] = 0, 0, 0
            
        df['volume_sma'] = df['volume'].rolling(20).mean()
        return df

    def detect_range_levels(self, df: pd.DataFrame) -> Tuple[float, float, bool]:
        """Определяет уровни поддержки/сопротивления по кластерам High/Low."""
        if df.empty:
            return 0, 0, False
        
        highs = df['high'].values
        lows = df['low'].values
        
        resistance = np.percentile(highs, 90)
        support = np.percentile(lows, 10)
        
        # Проверка, что диапазон достаточно широкий и не является флэтом на одном уровне
        confidence = (resistance - support) / support > 0.01
        return support, resistance, confidence

# ------------------- 3. ML-фильтр с адаптивным переобучением -------------------
class MLSignalFilter:
    def __init__(self):
        self.model: Optional[RandomForestClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.best_accuracy = 0.0
        self.load_model()
    
    def load_model(self):
        if os.path.exists(Config.MODEL_PATH) and os.path.exists(Config.SCALER_PATH):
            self.model = joblib.load(Config.MODEL_PATH)
            self.scaler = joblib.load(Config.SCALER_PATH)
            logger.info("ML-модель загружена")
    
    def save_model(self):
        if self.model and self.scaler:
            joblib.dump(self.model, Config.MODEL_PATH)
            joblib.dump(self.scaler, Config.SCALER_PATH)
            logger.info(f"Модель сохранена (точность: {self.best_accuracy:.2%})")
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        features['rsi'] = df['rsi'].fillna(0)
        features['macd'] = df['macd'].fillna(0)
        features['macd_histogram'] = df['macd_histogram'].fillna(0)
        features['adx'] = df['adx'].fillna(0)
        features['atr'] = df['atr'].fillna(0)
        return features
    
    def train(self, df: pd.DataFrame, target_shift: int = 5):
        if df.empty or len(df) < 100:
            return False
        
        df_copy = df.copy()
        features = self.prepare_features(df_copy)
        df_copy['future_return'] = df_copy['close'].shift(-target_shift) / df_copy['close'] - 1
        df_copy['target'] = (df_copy['future_return'] > 0).astype(int)
        df_copy.dropna(inplace=True)
        
        X = features.loc[df_copy.index].values
        y = df_copy['target'].values
        
        if len(np.unique(y)) < 2:
            return False
        
        tscv = TimeSeriesSplit(n_splits=3)
        current_accuracy = 0.0
        best_in_session = None
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            
            model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
            model.fit(X_train_scaled, y_train)
            
            fold_accuracy = model.score(X_val_scaled, y_val)
            current_accuracy += fold_accuracy
            
            if best_in_session is None:
                best_in_session = (model, scaler, fold_accuracy)
            elif fold_accuracy > best_in_session[2]:
                best_in_session = (model, scaler, fold_accuracy)
        
        current_accuracy /= 3
        
        if current_accuracy > self.best_accuracy and best_in_session is not None:
            self.model = best_in_session[0]
            self.scaler = best_in_session[1]
            self.best_accuracy = current_accuracy
            self.save_model()
            logger.info(f"ML: Модель обновлена! Точность: {current_accuracy:.2%}")
            return True
        
        logger.info(f"ML: Точность: {current_accuracy:.2%} (лучшая: {self.best_accuracy:.2%})")
        return False
    
    def predict(self, df: pd.DataFrame) -> bool:
        if self.model is None or self.scaler is None:
            return True  # Пропускаем, если модели нет
        
        features = self.prepare_features(df)
        if features.empty:
            return False
        X = features.iloc[-1:].values
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)[0] == 1

# ------------------- 4. Торговая стратегия -------------------
class RangeTradingStrategy:
    def __init__(self, market_data: MarketData, ml_filter: MLSignalFilter):
        self.market = market_data
        self.ml_filter = ml_filter
        self.open_positions: Dict[str, Dict] = {}
    
    def open_position(self, symbol: str, signal: Dict):
        """Открывает виртуальную позицию (paper trading)."""
        self.open_positions[symbol] = signal.copy()
        self.open_positions[symbol]['entry_time'] = datetime.now().isoformat()
        logger.info(f"Позиция открыта: {symbol} {signal['type']}")
    
    def close_position(self, symbol: str):
        """Закрывает виртуальную позицию."""
        if symbol in self.open_positions:
            del self.open_positions[symbol]
            logger.info(f"Позиция закрыта: {symbol}")
    
    def generate_signal(self, symbol: str) -> Optional[Dict]:
        # Проверка: если уже есть открытая позиция по этому символу
        if symbol in self.open_positions:
            return None
        
        # 1. Фильтр старшего таймфрейма
        df_4h = self.market.fetch_ohlcv(symbol, '4h', 100)
        if df_4h.empty:
            return None
        df_4h = self.market.calculate_indicators(df_4h)
        if df_4h.empty or df_4h['adx'].iloc[-1] > Config.ADX_THRESHOLD:
            return None
            
        # 2. Основные данные
        df = self.market.fetch_ohlcv(symbol, '15m', 100)
        if df.empty:
            return None
        df = self.market.calculate_indicators(df)
        if df.empty:
            return None
        
        support, resistance, range_exists = self.market.detect_range_levels(df)
        if not range_exists:
            return None
        
        # 3. Проверка условий входа
        if len(df) < 2:
            return None
        row = df.iloc[-1]
        prev_row = df.iloc[-2]
        price = row['close']
        
        # Фильтр объемов
        if row['volume'] < row['volume_sma'] * 0.8:
            return None
        
        # Принцип: RSI + MACD + ADX строго вместе
        is_range = row['adx'] < Config.ADX_THRESHOLD
        if not is_range:
            return None
        
        signal_type = None
        
        # Сигнал на покупку
        rsi_oversold_reversal = prev_row['rsi'] < Config.RSI_OVERSOLD and row['rsi'] >= Config.RSI_OVERSOLD
        macd_bullish = row['macd'] > row['macd_signal']
        near_support = abs(price - support) / price < 0.015
        
        if rsi_oversold_reversal and macd_bullish and near_support:
            signal_type = "BUY"
            
        # Сигнал на продажу
        rsi_overbought_reversal = prev_row['rsi'] > Config.RSI_OVERBOUGHT and row['rsi'] <= Config.RSI_OVERBOUGHT
        macd_bearish = row['macd'] < row['macd_signal']
        near_resistance = abs(price - resistance) / price < 0.015
        
        if rsi_overbought_reversal and macd_bearish and near_resistance:
            signal_type = "SELL"
        
        if signal_type is None:
            return None
        
        # 4. ML-фильтр
        if not self.ml_filter.predict(df):
            return None
            
        # 5. Расчет параметров сделки
        atr = row['atr']
        sl_distance = atr * Config.ATR_MULTIPLIER_SL
        tp_distance = atr * Config.ATR_MULTIPLIER_TP
        
        if signal_type == "BUY":
            sl = price - sl_distance
            tp = price + tp_distance
            entry_note = f"Лимитный: {price}"
        else:
            sl = price + sl_distance
            tp = price - tp_distance
            entry_note = f"Лимитный: {price}"
        
        signal = {
            'symbol': symbol,
            'type': signal_type,
            'price': price,
            'entry': entry_note,
            'sl': sl,
            'tp': tp,
            'rsi': row['rsi'],
            'adx': row['adx'],
            'support': support,
            'resistance': resistance,
            'r_multiple': tp_distance / sl_distance
        }
        
        logger.info(f"Сигнал: {signal['type']} {symbol} R:R={signal['r_multiple']:.1f}")
        return signal

# ------------------- 5. Telegram-уведомления с графиком -------------------
class TelegramNotifier:
    @staticmethod
    async def send_signal(signal: Dict, chart_image_path: str):
        if not Config.TELEGRAM_BOT_TOKEN or not Config.TELEGRAM_CHAT_ID:
            return
        
        # Проверяем, что файл графика существует
        if not os.path.exists(chart_image_path):
            logger.error(f"Файл графика не найден: {chart_image_path}")
            return
        
        signal_type_emoji = "🚀" if signal['type'] == "BUY" else "🔻"
        signal_type_text = "LONG" if signal['type'] == "BUY" else "SHORT"
        
        caption = f"""{signal_type_emoji} **{signal['type']} Сигнал: {signal['symbol']}**
**⏱️ TF:** 15m (фильтр 4H) | **🟢 RSI:** {signal['rsi']:.1f} | **📊 ADX:** {signal['adx']:.1f}
**📉 Диапазон:** ${signal['support']:.2f} ⇄ ${signal['resistance']:.2f} | **🤖 ML-фильтр:** ОДОБРЕН

**ДЕЙСТВИЕ:** Открыть **{signal_type_text}**
**🛑 Стоп-лосс:** ${signal['sl']:.2f} (ATR x{Config.ATR_MULTIPLIER_SL})
**✅ Тейк-профит:** ${signal['tp']:.2f} (ATR x{Config.ATR_MULTIPLIER_TP})
**💰 Соотношение R:R:** 1:{signal['r_multiple']:.1f}"""

        try:
            proxy = Config.TELEGRAM_PROXY if Config.USE_PROXY else None
            request = HTTPXRequest(proxy=proxy) if proxy else HTTPXRequest()
            bot = Bot(token=Config.TELEGRAM_BOT_TOKEN, request=request)
            with open(chart_image_path, 'rb') as photo:
                await bot.send_photo(
                    chat_id=Config.TELEGRAM_CHAT_ID,
                    photo=photo,
                    caption=caption,
                    parse_mode='Markdown'
                )
            logger.info("Сигнал в Telegram отправлен")
        except Exception as e:
            logger.error(f"Ошибка отправки в Telegram: {e}")
        finally:
            # Удаляем файл после отправки (или попытки)
            if os.path.exists(chart_image_path):
                os.remove(chart_image_path)

    @staticmethod
    def generate_chart(df: pd.DataFrame, symbol: str, levels: Optional[Tuple[float, float]] = None) -> str:
        """Генерирует график с обработкой ошибок записи."""
        try:
            fig = go.Figure(data=[go.Candlestick(x=df.index,
                    open=df['open'], high=df['high'],
                    low=df['low'], close=df['close'],
                    name='Price')])
            
            fig.add_trace(go.Scatter(x=df.index, y=df['rsi'], line=dict(color='orange', width=1), name='RSI'))
            
            if levels:
                fig.add_hline(y=levels[0], line_dash="dash", line_color="green", annotation_text="Support")
                fig.add_hline(y=levels[1], line_dash="dash", line_color="red", annotation_text="Resistance")
            
            fig.update_layout(title=f"{symbol} - Range Trading Signal", template="plotly_dark",
                            xaxis_rangeslider_visible=False, height=600, margin=dict(l=10, r=10, t=50, b=10))
            
            path = f"chart_{symbol}_{int(time.time())}.png"
            fig.write_image(path)
            return path
        except Exception as e:
            logger.error(f"Ошибка генерации графика: {e}")
            return ""

# ------------------- 6. Основной цикл бота -------------------

# Глобальное состояние для дашборда
bot_state = {
    "status": "stopped",
    "started_at": None,
    "top_pairs": [],
    "signals": [],          # последние 50 сигналов
    "open_positions": {},
    "ml_accuracy": 0.0,
    "ml_last_train": None,
    "scan_count": 0,
    "last_scan": None,
    "errors": [],           # последние 20 ошибок
    "pairs_scanned": 0,
    "error_count": 0,       # общий счётчик ошибок
    "last_error": None,     # последняя ошибка (время и сообщение)
}

class RangeTradingBot:
    def __init__(self):
        self.market_data = MarketData()
        self.ml_filter = MLSignalFilter()
        self.strategy = RangeTradingStrategy(self.market_data, self.ml_filter)
        self.top_pairs = self.market_data.fetch_top_pairs()
        self.notifier = TelegramNotifier()
        self.last_train_time = 0
        bot_state["top_pairs"] = self.top_pairs
        bot_state["ml_accuracy"] = self.ml_filter.best_accuracy
        bot_state["open_positions"] = self.strategy.open_positions
    
    async def run(self):
        logger.info("Бот запущен!")
        bot_state["status"] = "running"
        bot_state["started_at"] = datetime.now().isoformat()
        while True:
            try:
                # Авто-обновление топ-пар раз в 6 часов
                if datetime.now().hour % 6 == 0:
                    try:
                        self.top_pairs = self.market_data.fetch_top_pairs()
                        bot_state["top_pairs"] = self.top_pairs
                    except Exception as e:
                        logger.error(f"Ошибка обновления топ-пар: {e}")
                    await asyncio.sleep(5)
                
                # Переобучение ML раз в N часов
                if time.time() - self.last_train_time > Config.RETRAIN_INTERVAL_HOURS * 3600:
                    try:
                        for symbol in self.top_pairs[:10]:
                            df = self.market_data.fetch_ohlcv(symbol, '1h', 500)
                            if df.empty:
                                continue
                            df = self.market_data.calculate_indicators(df)
                            self.ml_filter.train(df)
                        self.last_train_time = time.time()
                        bot_state["ml_accuracy"] = self.ml_filter.best_accuracy
                        bot_state["ml_last_train"] = datetime.now().isoformat()
                    except Exception as e:
                        logger.error(f"Ошибка переобучения ML: {e}")
                
                # Поиск сигналов
                bot_state["pairs_scanned"] = 0
                for symbol in self.top_pairs:
                    if len(self.strategy.open_positions) >= Config.MAX_OPEN_POSITIONS:
                        break
                    try:
                        signal = self.strategy.generate_signal(symbol)
                        bot_state["pairs_scanned"] += 1
                        if signal:
                            # Открываем виртуальную позицию (paper trading)
                            self.strategy.open_position(symbol, signal)
                            
                            # Получаем данные для графика
                            df = self.market_data.fetch_ohlcv(symbol, '15m', 200)
                            if df.empty:
                                logger.warning(f"Нет данных для графика {symbol}")
                                continue
                            df = self.market_data.calculate_indicators(df)
                            chart_path = self.notifier.generate_chart(df, symbol, (signal['support'], signal['resistance']))
                            if chart_path:
                                await self.notifier.send_signal(signal, chart_path)
                            else:
                                logger.error("Не удалось создать график, сигнал не отправлен")
                            
                            # Сохраняем сигнал в историю
                            signal_entry = {**signal, "time": datetime.now().isoformat()}
                            bot_state["signals"].insert(0, signal_entry)
                            bot_state["signals"] = bot_state["signals"][:50]
                    except Exception as e:
                        logger.error(f"Ошибка обработки символа {symbol}: {e}")
                    # Небольшая задержка между запросами для избежания лимитов API
                    await asyncio.sleep(0.1)
                
                # Обновляем глобальное состояние после каждого скана
                bot_state["scan_count"] += 1
                bot_state["last_scan"] = datetime.now().isoformat()
                bot_state["open_positions"] = self.strategy.open_positions
              
                await asyncio.sleep(60)
                
            except Exception as e:
                err_msg = str(e)
                logger.error(f"Ошибка в главном цикле: {err_msg}")
                # Обновляем расширенные метрики ошибок
                bot_state["error_count"] += 1
                bot_state["last_error"] = {"time": datetime.now().isoformat(), "msg": err_msg}
                bot_state["errors"].insert(0, {"time": datetime.now().isoformat(), "msg": err_msg})
                bot_state["errors"] = bot_state["errors"][:20]
                await asyncio.sleep(30)

if __name__ == "__main__":
    bot = RangeTradingBot()
    asyncio.run(bot.run())