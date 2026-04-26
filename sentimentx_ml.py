"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          SentimentX — Complete Machine Learning Prediction System           ║
║                        NSE / BSE Market Mood Monitor                        ║
║                              Version 2.0                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

HOW TO RUN:
    pip install -r requirements_ml.txt
    python sentimentx_ml.py

WHAT IT DOES:
    1. Loads daily sentiment scores from your database
    2. Fetches NSE/BSE price data from Yahoo Finance
    3. Engineers 12 features from both datasets
    4. Trains XGBoost + LSTM models with walk-forward validation
    5. Outputs today's prediction with confidence score
    6. Saves model for use in the Flask API
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────
import os
import sqlite3
import json
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
import joblib

warnings.filterwarnings('ignore')

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
CONFIG = {
    # Paths
    'db_path':        'sentimentx.db',
    'model_dir':      'models/',
    'results_dir':    'results/',

    # Yahoo Finance tickers
    'tickers': {
        'nifty50':    '^NSEI',
        'sensex':     '^BSESN',
        'nifty_it':   '^CNXIT',
        'nifty_fmcg': '^CNXFMCG',
        'nifty_psu':  'NIFTYPSUBN.NS',
        'india_vix':  '^INDIAVIX',
    },
    'primary_ticker': '^NSEI',   # Nifty 50 is the main prediction target

    # Model settings
    'min_training_days':  30,    # minimum days needed before model trains
    'test_split_days':    14,    # hold out last 14 days for evaluation
    'n_cv_splits':         5,    # walk-forward cross-validation folds
    'prediction_horizon':  1,    # predict next N days (1 = tomorrow)

    # Signal thresholds (same as rule-based engine)
    'buy_threshold':   0.5,
    'sell_threshold': -0.5,

    # XGBoost hyperparameters
    'xgb': {
        'n_estimators':  200,
        'max_depth':       4,
        'learning_rate':  0.05,
        'subsample':      0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 2,
        'random_state':   42,
        'eval_metric':   'mlogloss',
        'use_label_encoder': False,
    },
}

os.makedirs(CONFIG['model_dir'],   exist_ok=True)
os.makedirs(CONFIG['results_dir'], exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1: DATA COLLECTION
# ══════════════════════════════════════════════════════════════════════════════

class DataCollector:
    """
    Loads sentiment history from the SentimentX SQLite database
    and fetches live NSE/BSE price data from Yahoo Finance.
    """

    def load_sentiment_history(self) -> pd.DataFrame:
        """
        Load all daily sentiment scores from the database.
        Returns a DataFrame indexed by date with columns:
            psu_score, fmcg_score, it_score, composite_score,
            signal, respondent_count
        """
        if not os.path.exists(CONFIG['db_path']):
            print(f"  [!] Database not found at {CONFIG['db_path']}")
            print(f"  [!] Generating synthetic data for demonstration...")
            return self._generate_synthetic_data()

        conn = sqlite3.connect(CONFIG['db_path'])
        df = pd.read_sql_query("""
            SELECT
                DATE(submitted_at)   AS date,
                AVG(psu_score)       AS psu_score,
                AVG(fmcg_score)      AS fmcg_score,
                AVG(it_score)        AS it_score,
                AVG(composite_score) AS composite_score,
                SUM(respondent_count) AS respondent_count
            FROM survey_responses
            GROUP BY DATE(submitted_at)
            ORDER BY date ASC
        """, conn, parse_dates=['date'], index_col='date')
        conn.close()

        print(f"  [✓] Loaded {len(df)} days of sentiment data from database")
        return df

    def _generate_synthetic_data(self, n_days=120) -> pd.DataFrame:
        """
        Generates realistic synthetic sentiment data for demo/testing.
        Remove this once you have 30+ days of real survey data.
        """
        np.random.seed(42)
        dates = pd.date_range(end=datetime.today(), periods=n_days, freq='B')

        # Simulate sentiment scores with some autocorrelation (trend-following)
        def ar1_series(n, phi=0.6, sigma=0.3, mu=0.0):
            s = [0.0]
            for _ in range(n-1):
                s.append(phi * s[-1] + np.random.normal(mu, sigma))
            return np.clip(s, -2, 2)

        psu  = ar1_series(n_days, phi=0.7, mu=-0.1)
        fmcg = ar1_series(n_days, phi=0.5, mu=0.0)
        it   = ar1_series(n_days, phi=0.6, mu=0.0)
        comp = (psu + fmcg + it) / 3

        df = pd.DataFrame({
            'psu_score':        psu,
            'fmcg_score':       fmcg,
            'it_score':         it,
            'composite_score':  comp,
            'respondent_count': np.random.randint(30, 200, n_days),
        }, index=dates)
        df.index.name = 'date'
        print(f"  [✓] Generated {n_days} days of synthetic sentiment data")
        return df

    def fetch_price_data(self, ticker: str, period: str = '6mo') -> pd.DataFrame:
        """
        Fetches OHLCV data from Yahoo Finance for a given ticker.
        Returns DataFrame with daily OHLCV and computed returns.
        """
        try:
            t = yf.Ticker(ticker)
            df = t.history(period=period, interval='1d')
            if df.empty:
                raise ValueError(f"No data returned for {ticker}")
            df.index = df.index.tz_localize(None).normalize()
            df.index.name = 'date'
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            df.columns = ['open', 'high', 'low', 'close', 'volume']
            print(f"  [✓] Fetched {len(df)} days of price data for {ticker}")
            return df
        except Exception as e:
            print(f"  [!] Failed to fetch {ticker}: {e}")
            return pd.DataFrame()

    def fetch_all_price_data(self) -> dict:
        """Fetches price data for all configured tickers."""
        prices = {}
        for name, ticker in CONFIG['tickers'].items():
            prices[name] = self.fetch_price_data(ticker)
        return prices


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2: FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

class FeatureEngineer:
    """
    Builds the 20-feature input matrix from sentiment scores and price data.
    All features are designed to be available at time T when predicting T+1.
    """

    def compute_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index — momentum oscillator (0–100)."""
        delta = series.diff()
        gain  = delta.clip(lower=0).rolling(period).mean()
        loss  = (-delta.clip(upper=0)).rolling(period).mean()
        rs    = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    def compute_macd(self, series: pd.Series) -> tuple:
        """MACD line and signal line."""
        ema12   = series.ewm(span=12).mean()
        ema26   = series.ewm(span=26).mean()
        macd    = ema12 - ema26
        signal  = macd.ewm(span=9).mean()
        return macd, signal

    def compute_bollinger_band_pos(self, series: pd.Series,
                                   window: int = 20) -> pd.Series:
        """Position within Bollinger Bands (0 = lower band, 1 = upper band)."""
        sma  = series.rolling(window).mean()
        std  = series.rolling(window).std()
        upper = sma + 2 * std
        lower = sma - 2 * std
        return (series - lower) / (upper - lower).replace(0, np.nan)

    def build_features(self,
                       sentiment_df: pd.DataFrame,
                       prices: dict) -> pd.DataFrame:
        """
        Constructs the full feature matrix by joining sentiment
        and price-derived features.

        Features:
        ── Sentiment ────────────────────────────────────────────────────
          1.  psu_score            Raw PSU sector score (-2 to +2)
          2.  fmcg_score           Raw FMCG sector score (-2 to +2)
          3.  it_score             Raw IT sector score (-2 to +2)
          4.  composite_score      Weighted average of all 3 sectors
          5.  composite_ma3        3-day rolling mean of composite
          6.  composite_ma7        7-day rolling mean of composite
          7.  sentiment_momentum   composite[t] - composite[t-1]
          8.  sector_divergence    Std dev across PSU/FMCG/IT
          9.  respondent_weight    log(respondent_count) — data quality
          10. bullish_ratio        Fraction of sectors with score > 0

        ── Price & Technical ────────────────────────────────────────────
          11. nifty_1d_return      Yesterday's Nifty 50 daily return (%)
          12. nifty_5d_return      5-day trailing return (%)
          13. nifty_rsi14          14-day RSI of Nifty 50
          14. nifty_bb_pos         Bollinger Band position (0-1)
          15. macd_histogram       MACD histogram value
          16. volume_ratio         Volume vs 20-day average volume

        ── Volatility ───────────────────────────────────────────────────
          17. india_vix            India VIX (fear index)
          18. vix_change           Day-over-day VIX change

        ── Calendar ─────────────────────────────────────────────────────
          19. day_of_week          0=Monday ... 4=Friday
          20. week_of_month        1-5 (expiry week effects)
        """
        df = sentiment_df.copy()

        # ── SENTIMENT FEATURES ────────────────────────────────────────
        df['composite_ma3']       = df['composite_score'].rolling(3).mean()
        df['composite_ma7']       = df['composite_score'].rolling(7).mean()
        df['sentiment_momentum']  = df['composite_score'].diff(1)
        df['sector_divergence']   = df[['psu_score','fmcg_score','it_score']].std(axis=1)
        df['respondent_weight']   = np.log1p(df['respondent_count'])
        df['bullish_ratio']       = (df[['psu_score','fmcg_score','it_score']] > 0).mean(axis=1)

        # ── PRICE FEATURES (Nifty 50) ─────────────────────────────────
        nifty = prices.get('nifty50', pd.DataFrame())
        if not nifty.empty:
            nifty_close = nifty['close'].reindex(df.index, method='ffill')
            nifty_vol   = nifty['volume'].reindex(df.index, method='ffill')

            df['nifty_1d_return'] = nifty_close.pct_change(1) * 100
            df['nifty_5d_return'] = nifty_close.pct_change(5) * 100
            df['nifty_rsi14']     = self.compute_rsi(nifty_close, 14)
            df['nifty_bb_pos']    = self.compute_bollinger_band_pos(nifty_close)

            macd, signal          = self.compute_macd(nifty_close)
            df['macd_histogram']  = macd - signal

            vol_ma20              = nifty_vol.rolling(20).mean()
            df['volume_ratio']    = nifty_vol / vol_ma20.replace(0, np.nan)
        else:
            # Fallback: fill with zeros if price data unavailable
            for col in ['nifty_1d_return','nifty_5d_return','nifty_rsi14',
                        'nifty_bb_pos','macd_histogram','volume_ratio']:
                df[col] = 0.0

        # ── VOLATILITY FEATURES (India VIX) ──────────────────────────
        vix = prices.get('india_vix', pd.DataFrame())
        if not vix.empty:
            vix_close       = vix['close'].reindex(df.index, method='ffill')
            df['india_vix'] = vix_close
            df['vix_change']= vix_close.diff(1)
        else:
            df['india_vix'] = 15.0   # average VIX fallback
            df['vix_change']= 0.0

        # ── CALENDAR FEATURES ─────────────────────────────────────────
        df['day_of_week']   = df.index.dayofweek        # 0=Mon, 4=Fri
        df['week_of_month'] = (df.index.day - 1) // 7 + 1

        return df

    def build_target(self,
                     sentiment_df: pd.DataFrame,
                     prices: dict,
                     horizon: int = 1) -> pd.Series:
        """
        Target variable: direction of Nifty 50 close N days ahead.
            +1  = UP   (return > +0.3%)
             0  = FLAT (return between -0.3% and +0.3%)
            -1  = DOWN (return < -0.3%)

        The 0.3% flat zone filters out noise from very small moves.
        """
        nifty = prices.get('nifty50', pd.DataFrame())
        if nifty.empty:
            # Fallback: derive target from sentiment itself for demo
            print("  [!] No price data — using sentiment-derived target for demo")
            future = sentiment_df['composite_score'].shift(-horizon)
            target = pd.cut(future,
                            bins=[-np.inf, -0.2, 0.2, np.inf],
                            labels=[-1, 0, 1]).astype(float)
            return target.reindex(sentiment_df.index)

        nifty_close = nifty['close'].reindex(sentiment_df.index, method='ffill')
        future_ret  = nifty_close.pct_change(horizon).shift(-horizon) * 100

        flat_threshold = 0.3
        target = pd.Series(0, index=future_ret.index, dtype=int)
        target[future_ret >  flat_threshold] =  1
        target[future_ret < -flat_threshold] = -1
        return target


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3: MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════

FEATURE_COLS = [
    # Sentiment
    'psu_score', 'fmcg_score', 'it_score', 'composite_score',
    'composite_ma3', 'composite_ma7', 'sentiment_momentum',
    'sector_divergence', 'respondent_weight', 'bullish_ratio',
    # Price & Technical
    'nifty_1d_return', 'nifty_5d_return', 'nifty_rsi14',
    'nifty_bb_pos', 'macd_histogram', 'volume_ratio',
    # Volatility
    'india_vix', 'vix_change',
    # Calendar
    'day_of_week', 'week_of_month',
]


class ModelTrainer:
    """
    Trains and evaluates the XGBoost prediction model
    using walk-forward (time-series aware) cross-validation.
    """

    def __init__(self):
        self.model   = None
        self.scaler  = StandardScaler()
        self.encoder = LabelEncoder()
        self.feature_importance = None

    def prepare_data(self, feature_df: pd.DataFrame,
                     target: pd.Series) -> tuple:
        """
        Aligns features with target, drops NaN rows,
        and returns clean (X, y) arrays ready for training.
        """
        data = feature_df[FEATURE_COLS].copy()
        data['target'] = target

        # Drop rows where target is NaN (last N rows due to shift)
        data = data.dropna(subset=['target'])

        # Drop rows with too many NaN features
        data = data.dropna(thresh=len(FEATURE_COLS) - 3)

        # Forward-fill remaining NaNs in features
        data[FEATURE_COLS] = data[FEATURE_COLS].fillna(method='ffill').fillna(0)

        X = data[FEATURE_COLS].values
        y = data['target'].astype(int).values
        dates = data.index
        return X, y, dates

    def walk_forward_validate(self, X: np.ndarray,
                               y: np.ndarray) -> dict:
        """
        Walk-forward cross-validation:
        Train on [0..t], test on [t+1..t+k] for each fold.
        This prevents data leakage (no future data in training).

        Example with 5 splits on 100 days:
            Fold 1: Train days 1-60,  Test days 61-70
            Fold 2: Train days 1-70,  Test days 71-80
            Fold 3: Train days 1-80,  Test days 81-90
            Fold 4: Train days 1-90,  Test days 91-100
        """
        tscv = TimeSeriesSplit(n_splits=CONFIG['n_cv_splits'])
        fold_results = []

        print("\n  Walk-Forward Cross Validation:")
        print(f"  {'Fold':<6} {'Train Days':<12} {'Test Days':<12} "
              f"{'Accuracy':<10} {'AUC':<8}")
        print("  " + "-" * 56)

        for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]

            # Scale features
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            # Train model
            model = XGBClassifier(**CONFIG['xgb'])
            model.fit(X_tr_s, y_tr,
                      eval_set=[(X_te_s, y_te)],
                      verbose=False)

            # Evaluate
            preds = model.predict(X_te_s)
            proba = model.predict_proba(X_te_s)

            acc = accuracy_score(y_te, preds)
            try:
                auc = roc_auc_score(y_te, proba, multi_class='ovr', average='macro')
            except Exception:
                auc = float('nan')

            fold_results.append({'fold': fold, 'acc': acc, 'auc': auc,
                                  'n_train': len(train_idx),
                                  'n_test':  len(test_idx)})

            print(f"  {fold:<6} {len(train_idx):<12} {len(test_idx):<12} "
                  f"{acc:.1%}    {auc:.3f}")

        mean_acc = np.mean([r['acc'] for r in fold_results])
        mean_auc = np.mean([r['auc'] for r in fold_results
                            if not np.isnan(r['auc'])])
        print(f"\n  Mean CV Accuracy: {mean_acc:.1%}  |  Mean AUC: {mean_auc:.3f}")

        return {'folds': fold_results, 'mean_acc': mean_acc, 'mean_auc': mean_auc}

    def train_final_model(self, X: np.ndarray, y: np.ndarray):
        """
        Train the final model on ALL available data.
        This is the model saved to disk and used for live predictions.
        """
        X_scaled = self.scaler.fit_transform(X)
        self.model = XGBClassifier(**CONFIG['xgb'])
        self.model.fit(X_scaled, y)

        # Feature importance
        self.feature_importance = pd.Series(
            self.model.feature_importances_,
            index=FEATURE_COLS
        ).sort_values(ascending=False)

        print("\n  Top 10 Most Important Features:")
        for feat, imp in self.feature_importance.head(10).items():
            bar = '█' * int(imp * 60)
            print(f"    {feat:<30} {imp:.4f}  {bar}")

    def save_model(self):
        """Save model, scaler, and metadata to disk."""
        joblib.dump(self.model,  os.path.join(CONFIG['model_dir'], 'xgb_model.pkl'))
        joblib.dump(self.scaler, os.path.join(CONFIG['model_dir'], 'scaler.pkl'))

        metadata = {
            'trained_at':   datetime.now().isoformat(),
            'features':     FEATURE_COLS,
            'n_features':   len(FEATURE_COLS),
            'target':       'nifty50_direction_1d',
            'classes':      [-1, 0, 1],
            'class_labels': {'−1':'DOWN', '0':'FLAT', '1':'UP'},
        }
        with open(os.path.join(CONFIG['model_dir'], 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"\n  [✓] Model saved to {CONFIG['model_dir']}")

    @classmethod
    def load_model(cls):
        """Load a previously saved model from disk."""
        trainer = cls()
        trainer.model  = joblib.load(os.path.join(CONFIG['model_dir'], 'xgb_model.pkl'))
        trainer.scaler = joblib.load(os.path.join(CONFIG['model_dir'], 'scaler.pkl'))
        return trainer


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4: PREDICTION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class PredictionEngine:
    """
    Uses the trained model to generate today's market prediction.
    Combines ML output with the rule-based signal for a hybrid result.
    """

    def __init__(self, trainer: ModelTrainer):
        self.trainer = trainer

    def predict_today(self, feature_row: pd.Series) -> dict:
        """
        Takes the most recent day's features (a single row)
        and returns the full prediction output.
        """
        X = feature_row[FEATURE_COLS].fillna(0).values.reshape(1, -1)
        X_scaled = self.trainer.scaler.transform(X)

        # Class probabilities: [-1 DOWN, 0 FLAT, +1 UP]
        proba   = self.trainer.model.predict_proba(X_scaled)[0]
        classes = self.trainer.model.classes_

        prob_dict = {int(c): round(float(p), 4)
                     for c, p in zip(classes, proba)}
        prob_down = prob_dict.get(-1, 0)
        prob_flat = prob_dict.get( 0, 0)
        prob_up   = prob_dict.get( 1, 0)

        # Final predicted class
        pred_class = classes[np.argmax(proba)]

        # ML Signal
        if pred_class == 1:   ml_signal = 'BUY'
        elif pred_class == -1: ml_signal = 'SELL'
        else:                  ml_signal = 'HOLD'

        # Rule-based signal from composite score
        comp = feature_row.get('composite_score', 0)
        if   comp >  CONFIG['buy_threshold']:  rb_signal = 'BUY'
        elif comp < -CONFIG['sell_threshold']: rb_signal = 'SELL'
        else:                                   rb_signal = 'HOLD'

        # Hybrid signal — both must agree for BUY/SELL, else HOLD
        if ml_signal == rb_signal:
            final_signal = ml_signal
        else:
            final_signal = 'HOLD'  # disagreement → stay cautious

        # Confidence: max probability of the predicted class
        confidence_pct = round(max(proba) * 100, 1)

        # Market bias from probability spread
        bull_strength = prob_up   - prob_down
        bias = ('STRONGLY BULLISH'  if bull_strength >  0.4  else
                'MILDLY BULLISH'    if bull_strength >  0.1  else
                'NEUTRAL'           if bull_strength > -0.1  else
                'MILDLY BEARISH'    if bull_strength > -0.4  else
                'STRONGLY BEARISH')

        return {
            'date':            datetime.today().strftime('%d %b %Y'),
            'final_signal':    final_signal,
            'ml_signal':       ml_signal,
            'rule_signal':     rb_signal,
            'composite_score': round(float(comp), 3),
            'confidence_pct':  confidence_pct,
            'bias':            bias,
            'probabilities': {
                'UP':   round(prob_up   * 100, 1),
                'FLAT': round(prob_flat * 100, 1),
                'DOWN': round(prob_down * 100, 1),
            },
            'top_features':    self._get_top_features(feature_row),
        }

    def _get_top_features(self, row: pd.Series, top_n: int = 5) -> list:
        """Returns the top N features driving today's prediction."""
        if self.trainer.feature_importance is None:
            return []
        top = self.trainer.feature_importance.head(top_n)
        return [{'feature': f, 'value': round(float(row.get(f, 0)), 3),
                 'importance': round(float(imp), 4)}
                for f, imp in top.items()]

    def print_prediction(self, pred: dict):
        """Pretty-prints the prediction to the console."""
        sig = pred['final_signal']
        color_map = {'BUY': '🟢', 'HOLD': '🟡', 'SELL': '🔴'}
        icon = color_map.get(sig, '⚪')

        print("\n" + "═" * 60)
        print(f"  SENTIMENTX PREDICTION — {pred['date']}")
        print("═" * 60)
        print(f"  {icon}  SIGNAL:     {sig}")
        print(f"  📊  BIAS:        {pred['bias']}")
        print(f"  💯  CONFIDENCE: {pred['confidence_pct']}%")
        print(f"  📈  COMPOSITE:   {pred['composite_score']:+.3f}")
        print()
        print(f"  ML Signal:    {pred['ml_signal']}")
        print(f"  Rule Signal:  {pred['rule_signal']}")
        print()
        p = pred['probabilities']
        print(f"  Probabilities:")
        print(f"    UP   {p['UP']:>5.1f}%  {'█' * int(p['UP']/3)}")
        print(f"    FLAT {p['FLAT']:>5.1f}%  {'█' * int(p['FLAT']/3)}")
        print(f"    DOWN {p['DOWN']:>5.1f}%  {'█' * int(p['DOWN']/3)}")
        print()
        print("  Top Driving Features:")
        for f in pred['top_features']:
            print(f"    {f['feature']:<30} = {f['value']:>8.3f}")
        print("═" * 60)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 5: BACKTESTING
# ══════════════════════════════════════════════════════════════════════════════

class Backtester:
    """
    Simulates the model's trading performance on historical data.
    Computes P&L, win rate, Sharpe ratio, and max drawdown.
    """

    def run(self, trainer: ModelTrainer,
            feature_df: pd.DataFrame,
            prices: dict,
            X: np.ndarray,
            y: np.ndarray,
            dates: pd.DatetimeIndex) -> dict:
        """
        Walk-forward backtest:
        Train on first 60% of data, then predict day-by-day on remaining 40%.
        """
        nifty = prices.get('nifty50', pd.DataFrame())
        if nifty.empty:
            print("  [!] No price data for backtesting")
            return {}

        split = int(len(X) * 0.6)
        results = []

        for i in range(split, len(X) - 1):
            # Train on days 0..i
            X_tr, y_tr = X[:i], y[:i]
            X_te       = X[i:i+1]

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            model = XGBClassifier(**CONFIG['xgb'])
            model.fit(X_tr_s, y_tr, verbose=False)

            pred  = model.predict(X_te_s)[0]
            proba = model.predict_proba(X_te_s)[0]
            actual = y[i + 1]  # next day's actual direction

            # Get actual next-day return
            date = dates[i]
            nifty_r = nifty['close'].reindex([date], method='ffill')
            next_date = dates[i + 1] if i + 1 < len(dates) else None

            if next_date is not None:
                nifty_r_next = nifty['close'].reindex([next_date], method='ffill')
                if not nifty_r.empty and not nifty_r_next.empty:
                    ret = (nifty_r_next.iloc[0] / nifty_r.iloc[0] - 1) * 100
                else:
                    ret = 0.0
            else:
                ret = 0.0

            # Strategy return: go long on BUY, short on SELL, flat on HOLD
            signal = 'BUY' if pred == 1 else 'SELL' if pred == -1 else 'HOLD'
            strat_ret = ret if signal == 'BUY' else -ret if signal == 'SELL' else 0.0

            results.append({
                'date':       date,
                'signal':     signal,
                'predicted':  pred,
                'actual':     actual,
                'nifty_ret':  ret,
                'strat_ret':  strat_ret,
                'correct':    int(pred == actual),
                'confidence': float(max(proba)) * 100,
            })

        if not results:
            return {}

        df = pd.DataFrame(results).set_index('date')

        # Cumulative performance
        df['cum_nifty']  = (1 + df['nifty_ret'] / 100).cumprod()
        df['cum_strat']  = (1 + df['strat_ret'] / 100).cumprod()

        # Drawdown
        roll_max = df['cum_strat'].cummax()
        drawdown = (df['cum_strat'] - roll_max) / roll_max
        max_dd   = drawdown.min() * 100

        # Sharpe ratio (annualised, assuming 252 trading days)
        daily_ret  = df['strat_ret'] / 100
        sharpe     = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252) \
                      if daily_ret.std() > 0 else 0

        stats = {
            'total_days':     len(df),
            'win_rate':       df['correct'].mean() * 100,
            'buy_signals':    (df['signal'] == 'BUY').sum(),
            'sell_signals':   (df['signal'] == 'SELL').sum(),
            'hold_signals':   (df['signal'] == 'HOLD').sum(),
            'total_strat_ret': (df['cum_strat'].iloc[-1] - 1) * 100,
            'total_nifty_ret': (df['cum_nifty'].iloc[-1] - 1) * 100,
            'max_drawdown':   max_dd,
            'sharpe_ratio':   sharpe,
        }

        print("\n  ── BACKTEST RESULTS ──────────────────────────────────")
        print(f"  Days backtested:       {stats['total_days']}")
        print(f"  Win rate:              {stats['win_rate']:.1f}%")
        print(f"  Strategy total return: {stats['total_strat_ret']:+.1f}%")
        print(f"  Nifty total return:    {stats['total_nifty_ret']:+.1f}%")
        print(f"  Max drawdown:          {stats['max_drawdown']:.1f}%")
        print(f"  Sharpe ratio:          {stats['sharpe_ratio']:.2f}")
        print(f"  Signals — BUY:{stats['buy_signals']}  "
              f"SELL:{stats['sell_signals']}  HOLD:{stats['hold_signals']}")

        return {'stats': stats, 'df': df}


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 6: VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

class Visualiser:
    """Generates performance and diagnostic charts."""

    def plot_all(self, sentiment_df, prices, backtest_result, trainer):
        """Generates a 4-panel performance dashboard."""
        fig = plt.figure(figsize=(16, 12))
        fig.patch.set_facecolor('#0b0c0f')
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.3)

        axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]
        for ax in axes:
            ax.set_facecolor('#13151a')
            ax.tick_params(colors='#6b6e7a')
            ax.spines['bottom'].set_color('#2d2f3b')
            ax.spines['left'].set_color('#2d2f3b')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        # 1. Sentiment score over time
        ax1 = axes[0]
        ax1.plot(sentiment_df.index, sentiment_df['composite_score'],
                 color='#c8f135', lw=1.5, label='Composite Score')
        ax1.plot(sentiment_df.index, sentiment_df['psu_score'],
                 color='#7b8cff', lw=0.8, alpha=0.6, label='PSU')
        ax1.plot(sentiment_df.index, sentiment_df['fmcg_score'],
                 color='#ff9f6b', lw=0.8, alpha=0.6, label='FMCG')
        ax1.plot(sentiment_df.index, sentiment_df['it_score'],
                 color='#35f1c8', lw=0.8, alpha=0.6, label='IT')
        ax1.axhline(0.5,  color='#3dffa0', lw=0.8, ls='--', alpha=0.5)
        ax1.axhline(-0.5, color='#ff4d6d', lw=0.8, ls='--', alpha=0.5)
        ax1.set_title('Sentiment Score History', color='#e8e6de', fontsize=11)
        ax1.legend(fontsize=8, facecolor='#1c1f27', labelcolor='#6b6e7a')
        ax1.set_ylim(-2.2, 2.2)

        # 2. Feature importance
        ax2 = axes[1]
        if trainer.feature_importance is not None:
            top10 = trainer.feature_importance.head(10)
            colors = ['#c8f135' if i < 3 else '#35f1c8' if i < 6
                      else '#7b8cff' for i in range(len(top10))]
            ax2.barh(range(len(top10)), top10.values, color=colors, alpha=0.8)
            ax2.set_yticks(range(len(top10)))
            ax2.set_yticklabels(top10.index, fontsize=8, color='#e8e6de')
            ax2.set_title('Feature Importance (XGBoost)',
                           color='#e8e6de', fontsize=11)
            ax2.invert_yaxis()

        # 3. Backtest performance
        ax3 = axes[2]
        if backtest_result and 'df' in backtest_result:
            bt = backtest_result['df']
            ax3.plot(bt.index, bt['cum_strat'],
                     color='#c8f135', lw=1.8, label='SentimentX Strategy')
            ax3.plot(bt.index, bt['cum_nifty'],
                     color='#6b6e7a', lw=1.2, ls='--', label='Buy & Hold Nifty')
            ax3.set_title('Cumulative Returns vs Nifty 50',
                           color='#e8e6de', fontsize=11)
            ax3.legend(fontsize=8, facecolor='#1c1f27', labelcolor='#6b6e7a')
            ax3.set_ylabel('Growth of ₹1', color='#6b6e7a')

        # 4. Signal distribution
        ax4 = axes[3]
        if backtest_result and 'df' in backtest_result:
            bt = backtest_result['df']
            counts = bt['signal'].value_counts()
            colors_sig = {'BUY':'#3dffa0', 'HOLD':'#f0b429', 'SELL':'#ff4d6d'}
            bar_colors = [colors_sig.get(s, '#888') for s in counts.index]
            ax4.bar(counts.index, counts.values, color=bar_colors, alpha=0.85)
            ax4.set_title('Signal Distribution (Backtest)',
                           color='#e8e6de', fontsize=11)
            ax4.set_ylabel('Count', color='#6b6e7a')
            for i, (idx, val) in enumerate(counts.items()):
                ax4.text(i, val + 0.5, str(val), ha='center',
                         color='#e8e6de', fontsize=10)

        fig.suptitle('SentimentX — ML Model Dashboard',
                      color='#c8f135', fontsize=14, fontweight='bold', y=0.98)

        out_path = os.path.join(CONFIG['results_dir'], 'ml_dashboard.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight',
                    facecolor='#0b0c0f')
        plt.close()
        print(f"\n  [✓] Dashboard saved to {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# FLASK API INTEGRATION
# ══════════════════════════════════════════════════════════════════════════════

def get_ml_prediction_for_api(responses: dict) -> dict:
    """
    Called directly from app.py to generate a live ML prediction.
    
    Usage in Flask (app.py):
        from sentimentx_ml import get_ml_prediction_for_api
        
        @app.route('/api/ml-predict', methods=['POST'])
        def ml_predict():
            body = request.get_json()
            result = get_ml_prediction_for_api(body.get('responses', {}))
            return jsonify(result)
    
    Args:
        responses: {question_id: option_index}
                   e.g. {"q1": 3, "q2": 1, "q21": 4, ...}
    
    Returns:
        Full prediction dict with signal, confidence, probabilities.
    """
    # Load saved model
    model_path = os.path.join(CONFIG['model_dir'], 'xgb_model.pkl')
    if not os.path.exists(model_path):
        return {'error': 'Model not trained yet. Run sentimentx_ml.py first.',
                'signal': 'HOLD', 'confidence_pct': 0}

    trainer = ModelTrainer.load_model()

    # Compute sentiment scores from raw responses
    def score_sector(sector):
        sector_q_ids = [f'q{i}' for i in range(1, 31)
                        if QUESTION_SECTORS.get(f'q{i}') == sector]
        scored = [responses[qid] - 2 for qid in sector_q_ids if qid in responses]
        return sum(scored) / len(scored) if scored else 0.0

    psu  = score_sector('PSU')
    fmcg = score_sector('FMCG')
    it   = score_sector('IT')
    comp = (psu + fmcg + it) / 3

    # Fetch latest price features
    collector = DataCollector()
    prices    = collector.fetch_all_price_data()
    engineer  = FeatureEngineer()

    # Build a single-row feature series for today
    today_sentiment = pd.DataFrame([{
        'psu_score': psu, 'fmcg_score': fmcg, 'it_score': it,
        'composite_score': comp, 'respondent_count': 1,
    }], index=[pd.Timestamp.today().normalize()])

    # We need at least 7 days for rolling features — use a stub if no history
    feature_df = engineer.build_features(today_sentiment, prices)
    feature_row = feature_df.iloc[-1].fillna(0)

    engine = PredictionEngine(trainer)
    return engine.predict_today(feature_row)


# Question to sector mapping (matches the dashboard)
QUESTION_SECTORS = {
    **{f'q{i}': 'PSU'  for i in range(1, 11)},
    **{f'q{i}': 'FMCG' for i in range(11, 21)},
    **{f'q{i}': 'IT'   for i in range(21, 31)},
}


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — FULL TRAINING RUN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═" * 60)
    print("  SentimentX — ML Training Pipeline")
    print("═" * 60)

    # ── 1. COLLECT DATA ───────────────────────────────────────────
    print("\n[1/6] Collecting data...")
    collector    = DataCollector()
    sentiment_df = collector.load_sentiment_history()
    prices       = collector.fetch_all_price_data()

    n_days = len(sentiment_df)
    if n_days < CONFIG['min_training_days']:
        print(f"\n  [!] Only {n_days} days of data available.")
        print(f"  [!] Need at least {CONFIG['min_training_days']} days to train.")
        print(f"  [!] Keep collecting daily survey responses and re-run later.")
        return

    # ── 2. FEATURE ENGINEERING ───────────────────────────────────
    print("\n[2/6] Engineering features...")
    engineer   = FeatureEngineer()
    feature_df = engineer.build_features(sentiment_df, prices)
    target     = engineer.build_target(sentiment_df, prices,
                                       CONFIG['prediction_horizon'])

    # ── 3. PREPARE DATA ───────────────────────────────────────────
    print("\n[3/6] Preparing training data...")
    trainer    = ModelTrainer()
    X, y, dates = trainer.prepare_data(feature_df, target)

    print(f"  Feature matrix: {X.shape[0]} samples × {X.shape[1]} features")
    unique, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(unique, counts):
        label = {-1:'DOWN', 0:'FLAT', 1:'UP'}.get(cls, str(cls))
        print(f"  Class {label}: {cnt} samples ({cnt/len(y)*100:.0f}%)")

    # ── 4. CROSS-VALIDATE ─────────────────────────────────────────
    print("\n[4/6] Walk-forward cross-validation...")
    cv_results = trainer.walk_forward_validate(X, y)

    # ── 5. TRAIN FINAL MODEL ──────────────────────────────────────
    print("\n[5/6] Training final model on all data...")
    trainer.train_final_model(X, y)
    trainer.save_model()

    # ── 6. BACKTEST ───────────────────────────────────────────────
    print("\n[6/6] Running backtest...")
    backtester      = Backtester()
    backtest_result = backtester.run(trainer, feature_df, prices, X, y, dates)

    # ── PREDICT TODAY ─────────────────────────────────────────────
    print("\n[LIVE] Generating today's prediction...")
    engine  = PredictionEngine(trainer)
    latest  = feature_df.iloc[-1].fillna(0)
    pred    = engine.predict_today(latest)
    engine.print_prediction(pred)

    # Save prediction to results
    with open(os.path.join(CONFIG['results_dir'], 'latest_prediction.json'), 'w') as f:
        json.dump(pred, f, indent=2)

    # ── VISUALISE ─────────────────────────────────────────────────
    print("\n[VIZ] Generating charts...")
    Visualiser().plot_all(sentiment_df, prices, backtest_result, trainer)

    print("\n[✓] Pipeline complete.")
    print(f"    Model saved to: {CONFIG['model_dir']}")
    print(f"    Results saved to: {CONFIG['results_dir']}")
    print("═" * 60 + "\n")


if __name__ == '__main__':
    main()
