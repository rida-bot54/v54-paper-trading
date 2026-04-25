# ==========================================
# 🧠 V54 — RAPPORT QUOTIDIEN TELEGRAM
# ==========================================

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import warnings
import requests
from scipy.stats import norm
from io import BytesIO
import os

warnings.filterwarnings("ignore")
np.random.seed(42)

# ============================================================
# CONFIG (compacte pour GitHub Actions)
# ============================================================
INITIAL_CAPITAL     = 10_000
MAX_POSITION         = 0.50
WINDOW               = 30          # fenêtre glissante réduite
TARGET_VOL           = 0.04
POSITION_STICKINESS  = 0.60
TRANSACTION_COST     = 0.0005
SIGNAL_SMOOTHING     = 0.3
RSI_PERIOD           = 14

TRAIN_DAYS = 250
TEST_DAYS  = 30

N_HMM_STATES = 3
N_HMM_ITER   = 30

W_MOMENTUM = 0.35
W_HMM      = 0.30
W_FGI      = 0.20
W_SPY      = 0.15

DRAWDOWN_LIMIT = -0.15
VOL_SPIKE      = 0.08
TREND_DISAGREEMENT_FACTOR = 0.7
MA200_REDUCTION = 0.7

# ============================================================
# 1. TÉLÉCHARGEMENT DES DONNÉES
# ============================================================
def download_close(ticker, period="2y"):
    df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close = df["Close"].copy()
    close = close.ffill().dropna()
    return close

def fetch_fear_greed_index(limit=600):
    url = f"https://api.alternative.me/fng/?limit={limit}&format=json"
    resp = requests.get(url, timeout=10)
    data = resp.json()["data"]
    df = pd.DataFrame(data)
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="s")
    df["value"] = df["value"].astype(int)
    df = df.sort_values("timestamp").set_index("timestamp")
    return df

print("⏳ Téléchargement…")
btc_close = download_close("BTC-USD", "2y")
eth_close = download_close("ETH-USD", "2y")
spy_close = download_close("SPY", "2y")
fgi_df = fetch_fear_greed_index(600)

common_index = btc_close.index
for other in [eth_close, spy_close, fgi_df]:
    common_index = common_index.intersection(other.index)
common_index = common_index.sort_values()

btc_prices = btc_close.loc[common_index].values
eth_prices = eth_close.loc[common_index].values
spy_prices = spy_close.loc[common_index].values
fgi_raw = fgi_df.loc[common_index, "value"].values

fgi_values = np.roll(fgi_raw, 1)
fgi_values[0] = 50

btc_returns = np.diff(np.log(btc_prices))
eth_returns = np.diff(np.log(eth_prices))
spy_returns = np.diff(np.log(spy_prices))
fgi_values = fgi_values[1:]

min_len = min(len(btc_returns), len(eth_returns), len(spy_returns), len(fgi_values))
btc_returns = btc_returns[:min_len]; eth_returns = eth_returns[:min_len]
spy_returns = spy_returns[:min_len]; fgi_values = fgi_values[:min_len]
btc_prices = btc_prices[:min_len+1]; eth_prices = eth_prices[:min_len+1]

# ============================================================
# 2. HMM
# ============================================================
def baum_welch_vectorized(obs, n_states=3, n_iter=30):
    T = len(obs)
    rng = np.random.default_rng(42)
    quantiles = np.quantile(obs, [0.15, 0.85, 0.50])
    mu    = quantiles + rng.standard_normal(n_states)*0.0005
    sigma = np.array([0.04,0.02,0.015]) * np.exp(rng.standard_normal(n_states)*0.1)
    sigma = np.clip(sigma, 1e-4, None)
    A = np.full((n_states,n_states), 0.05/(n_states-1)); np.fill_diagonal(A,0.90)
    A /= A.sum(axis=1, keepdims=True)
    pi = np.ones(n_states)/n_states

    for _ in range(n_iter):
        B = norm.pdf(obs[:,None], mu[None,:], sigma[None,:])
        B = np.clip(B, 1e-300, None)
        alpha = np.zeros((T,n_states)); scale = np.zeros(T)
        alpha[0] = pi * B[0]; scale[0] = alpha[0].sum(); alpha[0] /= scale[0]
        for t in range(1,T):
            alpha[t] = B[t] * (alpha[t-1] @ A)
            scale[t] = alpha[t].sum(); alpha[t] /= (scale[t]+1e-300)
        beta = np.zeros((T,n_states)); beta[-1] = 1.0/(scale[-1]+1e-300)
        for t in range(T-2,-1,-1):
            beta[t] = (A * B[t+1] * beta[t+1]).sum(axis=1) / (scale[t]+1e-300)
        gamma = alpha*beta; gamma /= (gamma.sum(axis=1,keepdims=True)+1e-300)
        xi_num = (alpha[:-1,:,None]*A[None,:,:]*B[1:,None,:]*beta[1:,None,:])
        xi = xi_num/(xi_num.sum(axis=(1,2),keepdims=True)+1e-300)
        A_new = xi.sum(axis=0); A_new /= (A_new.sum(axis=1,keepdims=True)+1e-300)
        g_sum = gamma.sum(axis=0)
        mu_new = (gamma*obs[:,None]).sum(axis=0)/(g_sum+1e-300)
        diff = obs[:,None]-mu_new[None,:]
        sigma_new = np.sqrt((gamma*diff**2).sum(axis=0)/(g_sum+1e-300))
        sigma_new = np.clip(sigma_new,1e-4,None)
        pi_new = gamma[0]/(gamma[0].sum()+1e-300)
        A,mu,sigma,pi = A_new,mu_new,sigma_new,pi_new
    return A,mu,sigma,pi

def forward_update(belief, obs, A, mu, sigma):
    pred = A.T @ belief
    like = np.clip(norm.pdf(obs, mu, sigma), 1e-300, None)
    b = pred*like; return b/(b.sum()+1e-300)

# ============================================================
# 3. FACTEURS
# ============================================================
def momentum_factor(ret_hist):
    vol = np.std(ret_hist[-20:]) if len(ret_hist)>=20 else 0.02
    mom_5 = np.mean(ret_hist[-5:])/vol if len(ret_hist)>=5 else 0.0
    mom_20 = np.mean(ret_hist[-20:])/vol if len(ret_hist)>=20 else 0.0
    mom_60 = np.mean(ret_hist[-60:])/vol if len(ret_hist)>=60 else 0.0
    return float(np.tanh(0.2*mom_5+0.5*mom_20+0.3*mom_60))

def hmm_factor(belief, bear_state):
    return 1.0 - belief[bear_state]

def fgi_factor(fgi_val):
    if fgi_val<25: return 1.0
    elif fgi_val>75: return -0.5
    return 0.0

def spy_factor(spy_hist):
    if len(spy_hist)>=20: return float(np.sign(np.mean(spy_hist[-20:])))
    return 0.0

def rsi_moderator(price_history, period=14):
    if len(price_history)<period+1: return 1.0
    delta = np.diff(price_history[-period-1:])
    gain = np.where(delta>0, delta, 0.0); loss = np.where(delta<0, -delta, 0.0)
    avg_gain = np.mean(gain[-period:])+1e-10; avg_loss = np.mean(loss[-period:])+1e-10
    rs = avg_gain/avg_loss; rsi = 100.0 - 100.0/(1.0+rs)
    return 0.5+0.5*np.cos(np.pi*(rsi-50)/100)

def trend_filter(ret_hist, price_hist):
    signals = []
    if len(price_hist)>=50:
        ema20 = pd.Series(price_hist).ewm(span=20,adjust=False).mean().iloc[-1]
        ema50 = pd.Series(price_hist).ewm(span=50,adjust=False).mean().iloc[-1]
        signals.append(1.0 if ema20>ema50 else -1.0)
    if len(ret_hist)>=20:
        signals.append(1.0 if np.mean(ret_hist[-20:])>0 else -1.0)
    if not signals: return 0.0
    return np.mean(signals)

# ============================================================
# 4. BACKTEST (DERNIER MOIS)
# ============================================================
def run_v54_live():
    total_needed = TRAIN_DAYS + TEST_DAYS + WINDOW
    if len(btc_returns) < total_needed:
        raise ValueError("Pas assez de données")

    test_start = len(btc_returns) - TEST_DAYS - 1
    test_end   = len(btc_returns) - 1
    train_start = test_start - TRAIN_DAYS
    train_end   = test_start

    train_data = btc_returns[train_start:train_end]
    A_hmm, mu_hmm, sigma_hmm, pi_hmm = baum_welch_vectorized(train_data, N_HMM_STATES, N_HMM_ITER)
    bear_state = int(np.argmin(mu_hmm))

    belief = pi_hmm.copy()
    ret_hist_btc = list(btc_returns[train_end-WINDOW:train_end])
    ret_hist_eth = list(eth_returns[train_end-WINDOW:train_end])
    price_hist_btc = list(btc_prices[train_end-WINDOW:train_end])
    price_hist_eth = list(eth_prices[train_end-WINDOW:train_end])
    spy_hist = list(spy_returns[train_end-WINDOW:train_end])
    fgi_hist = list(fgi_values[train_end-WINDOW:train_end])

    capital = INITIAL_CAPITAL
    equity = [capital]
    pos_btc, pos_eth = [], []
    prev_pos_btc = prev_pos_eth = 0.0
    peak_capital = capital
    prev_signal = 0.0

    for t in range(test_start, test_end-1):
        ret_hist_btc.append(btc_returns[t]); ret_hist_eth.append(eth_returns[t])
        price_hist_btc.append(btc_prices[t]); price_hist_eth.append(eth_prices[t])
        spy_hist.append(spy_returns[t]); fgi_hist.append(fgi_values[t])
        if len(ret_hist_btc) > WINDOW:
            ret_hist_btc.pop(0); ret_hist_eth.pop(0)
            price_hist_btc.pop(0); price_hist_eth.pop(0)
            spy_hist.pop(0); fgi_hist.pop(0)

        belief = forward_update(belief, btc_returns[t], A_hmm, mu_hmm, sigma_hmm)

        mom = momentum_factor(ret_hist_btc)
        hmm = hmm_factor(belief, bear_state)
        fgi_sig = fgi_factor(fgi_hist[-1])
        spy_sig = spy_factor(spy_hist)

        raw = W_MOMENTUM*mom + W_HMM*hmm + W_FGI*fgi_sig + W_SPY*spy_sig
        smoothed = SIGNAL_SMOOTHING*prev_signal + (1-SIGNAL_SMOOTHING)*raw
        prev_signal = smoothed

        trend_dir = trend_filter(ret_hist_btc, price_hist_btc)
        if np.sign(smoothed) != np.sign(trend_dir) and trend_dir != 0:
            smoothed *= TREND_DISAGREEMENT_FACTOR

        rsi_w = rsi_moderator(price_hist_btc, RSI_PERIOD)
        smoothed *= rsi_w
        final_signal = np.clip(smoothed, -1.0, 1.0)

        vol_btc = np.std(ret_hist_btc[-30:]) if len(ret_hist_btc)>=30 else 0.02
        vol_eth = np.std(ret_hist_eth[-30:]) if len(ret_hist_eth)>=30 else 0.02

        bear_prob = belief[bear_state]
        regime_factor = 1.0 - 0.5*bear_prob

        target_btc = final_signal * MAX_POSITION * regime_factor
        target_eth = target_btc * 0.8

        pos_btc_new = POSITION_STICKINESS*prev_pos_btc + (1-POSITION_STICKINESS)*target_btc
        pos_eth_new = POSITION_STICKINESS*prev_pos_eth + (1-POSITION_STICKINESS)*target_eth

        scale_btc = TARGET_VOL/(vol_btc+1e-8); scale_eth = TARGET_VOL/(vol_eth+1e-8)
        pos_btc_new = np.clip(pos_btc_new*scale_btc, -MAX_POSITION, MAX_POSITION)
        pos_eth_new = np.clip(pos_eth_new*scale_eth, -MAX_POSITION, MAX_POSITION)

        # MA200
        if t >= 200:
            ma200_btc = pd.Series(btc_prices[t-199:t+1]).ewm(span=200,adjust=False).mean().iloc[-1]
            if btc_prices[t] <= ma200_btc: pos_btc_new *= MA200_REDUCTION
            ma200_eth = pd.Series(eth_prices[t-199:t+1]).ewm(span=200,adjust=False).mean().iloc[-1]
            if eth_prices[t] <= ma200_eth: pos_eth_new *= MA200_REDUCTION

        if len(price_hist_btc)>=10 and len(price_hist_eth)>=10:
            btc10 = price_hist_btc[-1]/price_hist_btc[-10]-1
            eth10 = price_hist_eth[-1]/price_hist_eth[-10]-1
            if eth10 < btc10: pos_eth_new *= 0.5

        dd = capital/(peak_capital+1e-8)-1
        if dd < DRAWDOWN_LIMIT: pos_btc_new *= 0.6; pos_eth_new *= 0.6
        if vol_btc > VOL_SPIKE: pos_btc_new *= 0.6
        if vol_eth > VOL_SPIKE: pos_eth_new *= 0.6

        cost_btc = TRANSACTION_COST*abs(pos_btc_new-prev_pos_btc)
        cost_eth = TRANSACTION_COST*abs(pos_eth_new-prev_pos_eth)

        pnl_btc = pos_btc_new*btc_returns[t+1] - cost_btc
        pnl_eth = pos_eth_new*eth_returns[t+1] - cost_eth
        capital = max(capital*(1+pnl_btc+pnl_eth), 1.0)

        equity.append(capital)
        pos_btc.append(pos_btc_new); pos_eth.append(pos_eth_new)
        prev_pos_btc = pos_btc_new; prev_pos_eth = pos_eth_new
        peak_capital = max(peak_capital, capital)

    # Métriques
    eq_arr = np.array(equity)
    btc_bh = INITIAL_CAPITAL * np.cumprod(1 + btc_returns[test_start:test_end-1])
    eth_bh = INITIAL_CAPITAL * np.cumprod(1 + eth_returns[test_start:test_end-1])

    rets = np.diff(np.log(eq_arr))
    sharpe = np.mean(rets)/(np.std(rets)+1e-10)*np.sqrt(252)
    max_dd = np.min(eq_arr/np.maximum.accumulate(eq_arr)-1)
    final_capital = eq_arr[-1]
    expo_btc = np.mean(np.abs(pos_btc))

    # Dernier signal
    last_signal = final_signal
    last_pos_btc = pos_btc_new
    last_pos_eth = pos_eth_new

    # Graphique
    plt.figure(figsize=(8,4))
    plt.plot(eq_arr, color="#58a6ff", lw=2, label="V54 Capital")
    plt.plot(np.concatenate([[INITIAL_CAPITAL], btc_bh]),
             color="#f78166", lw=1, alpha=0.7, label="BTC B&H")
    plt.plot(np.concatenate([[INITIAL_CAPITAL], eth_bh]),
             color="#d2a8ff", lw=1, alpha=0.7, label="ETH B&H")
    plt.title("V54 – Dernier mois", fontsize=12, fontweight="bold")
    plt.legend(fontsize=8); plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format="png", dpi=100, facecolor="white")
    buf.seek(0)
    plt.close()

    # Message Telegram
    msg = (
        f"📊 *V54 DAILY REPORT*\n\n"
        f"📅 Dernier mois : {test_start} → {test_end-1} jours\n"
        f"💰 Capital final : {final_capital:.0f} $\n"
        f"📈 Sharpe (ann.) : {sharpe:.3f}\n"
        f"📉 Max Drawdown  : {max_dd*100:.1f}%\n"
        f"⚖️ Expo BTC moy. : {expo_btc*100:.1f}%\n\n"
        f"🔔 *Dernier signal* : {last_signal:.3f}\n"
        f"📌 Position BTC   : {last_pos_btc*100:.1f}%\n"
        f"📌 Position ETH   : {last_pos_eth*100:.1f}%"
    )
    return msg, buf

# ============================================================
# 5. ENVOI TELEGRAM
# ============================================================
def send_telegram(token, chat_id, text, image_bytes):
    # Envoi texte
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    requests.post(url, data={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"})
    # Envoi image
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    files = {"photo": ("report.png", image_bytes, "image/png")}
    requests.post(url, data={"chat_id": chat_id}, files=files)

if __name__ == "__main__":
    token = os.environ["TELEGRAM_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    text, img = run_v54_live()
    send_telegram(token, chat_id, text, img)
    print("✅ Rapport envoyé sur Telegram")
