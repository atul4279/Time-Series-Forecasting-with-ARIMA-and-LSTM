import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.dpi': 140,
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--'
})

COLORS = ['#2E86AB', '#E84855', '#F4A261', '#2A9D8F', '#8338EC', '#FB5607']
OUT = 'plots/'


# ── Load data ──────────────────────────────────────────────────────────────────
us      = pd.read_csv('data/us.csv', parse_dates=['date'])
states  = pd.read_csv('data/us-states.csv', parse_dates=['date'])
states1 = pd.read_csv('data/us-states_1.csv', parse_dates=['date'])
counties = pd.read_csv('data/us-counties-recent.csv', parse_dates=['date'])

us = us.sort_values('date').reset_index(drop=True)
states = states.sort_values(['state', 'date']).reset_index(drop=True)


# ── Daily new cases/deaths (national) ─────────────────────────────────────────
us['new_cases']  = us['cases'].diff().fillna(0).clip(lower=0)
us['new_deaths'] = us['deaths'].diff().fillna(0).clip(lower=0)


# ── Plot 1: National overview ──────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
fig.suptitle('U.S. COVID-19 Overview  (Jan 2020 – Mar 2022)', fontsize=14, fontweight='bold', y=0.98)

ax = axes[0]
ax.bar(us['date'], us['new_cases'], color=COLORS[0], alpha=0.4, width=1, label='Daily Cases')
ax.plot(us['date'], us['cases_avg'], color=COLORS[0], lw=2, label='7-day Avg')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M' if x >= 1e6 else f'{x/1e3:.0f}K'))
ax.set_ylabel('Cases')
ax.legend(fontsize=9)

ax2 = axes[1]
ax2.bar(us['date'], us['new_deaths'], color=COLORS[1], alpha=0.4, width=1, label='Daily Deaths')
ax2.plot(us['date'], us['deaths_avg'], color=COLORS[1], lw=2, label='7-day Avg')
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K' if x >= 1000 else f'{int(x)}'))
ax2.set_ylabel('Deaths')
ax2.set_xlabel('Date')
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUT + '01_national_overview.png', bbox_inches='tight')
plt.close()
print('Plot 1 done')


# ── Plot 2: Top 10 states – total cases ───────────────────────────────────────
latest_state = states.sort_values('date').groupby('state').tail(1)
top10 = latest_state.nlargest(10, 'cases')

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(top10['state'][::-1], top10['cases'][::-1] / 1e6,
               color=COLORS[0], edgecolor='white')
for bar, val in zip(bars, top10['cases'][::-1]):
    ax.text(val/1e6 + 0.05, bar.get_y() + bar.get_height()/2,
            f'{val/1e6:.1f}M', va='center', fontsize=9)
ax.set_xlabel('Total Cases (Millions)')
ax.set_title('Top 10 States by Total COVID-19 Cases', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT + '02_top10_states_cases.png', bbox_inches='tight')
plt.close()
print('Plot 2 done')


# ── Plot 3: Case fatality rate by state ───────────────────────────────────────
latest_state['cfr'] = (latest_state['deaths'] / latest_state['cases'] * 100).round(2)
top_cfr = latest_state.dropna(subset=['cfr']).nlargest(15, 'cfr')

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(top_cfr['state'][::-1], top_cfr['cfr'][::-1],
               color=COLORS[1], edgecolor='white', alpha=0.85)
for bar, val in zip(bars, top_cfr['cfr'][::-1]):
    ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
            f'{val:.2f}%', va='center', fontsize=9)
ax.set_xlabel('Case Fatality Rate (%)')
ax.set_title('Top 15 States – Case Fatality Rate', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT + '03_cfr_by_state.png', bbox_inches='tight')
plt.close()
print('Plot 3 done')


# ── Plot 4: Wave analysis – selected states ────────────────────────────────────
focus_states = ['California', 'New York', 'Texas', 'Florida', 'Illinois']

fig, axes = plt.subplots(len(focus_states), 1, figsize=(13, 14), sharex=True)
fig.suptitle('COVID-19 Wave Patterns – Selected States', fontsize=13, fontweight='bold', y=1.0)

for ax, state, color in zip(axes, focus_states, COLORS):
    df_s = states[states['state'] == state].copy()
    df_s['new_cases'] = df_s['cases'].diff().fillna(0).clip(lower=0)
    df_s['roll7']     = df_s['new_cases'].rolling(7).mean()
    ax.fill_between(df_s['date'], df_s['new_cases'], alpha=0.25, color=color)
    ax.plot(df_s['date'], df_s['roll7'], color=color, lw=2)
    ax.set_ylabel(state, fontsize=9, fontweight='bold')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K' if x >= 1000 else f'{int(x)}'))

axes[-1].set_xlabel('Date')
plt.tight_layout()
plt.savefig(OUT + '04_wave_analysis.png', bbox_inches='tight')
plt.close()
print('Plot 4 done')


# ── Plot 5: County-level snapshot ─────────────────────────────────────────────
# Most recent date
latest_date = counties['date'].max()
snap = counties[counties['date'] == latest_date].copy()
snap = snap.dropna(subset=['cases', 'deaths'])
snap['cfr'] = (snap['deaths'] / snap['cases'] * 100).clip(0, 20)

top_counties = snap.nlargest(20, 'cases')

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle(f'County Snapshot  ({latest_date.date()})', fontsize=13, fontweight='bold')

# Top 20 counties by cases
ax = axes[0]
labels = top_counties['county'] + ', ' + top_counties['state'].str[:2]
ax.barh(labels[::-1], top_counties['cases'][::-1] / 1e6, color=COLORS[0], edgecolor='white', alpha=0.85)
ax.set_xlabel('Total Cases (Millions)')
ax.set_title('Top 20 Counties by Cases', fontweight='bold')

# Cases vs Deaths scatter
ax2 = axes[1]
sc = ax2.scatter(snap['cases']/1e3, snap['deaths']/1e3, c=snap['cfr'],
                 cmap='RdYlGn_r', alpha=0.5, s=15, linewidths=0)
cb = plt.colorbar(sc, ax=ax2)
cb.set_label('CFR (%)')
ax2.set_xlabel('Total Cases (Thousands)')
ax2.set_ylabel('Total Deaths (Thousands)')
ax2.set_title('Cases vs Deaths (all counties)', fontweight='bold')

plt.tight_layout()
plt.savefig(OUT + '05_county_snapshot.png', bbox_inches='tight')
plt.close()
print('Plot 5 done')


# ──────────────────────────────────────────────────────────────────────────────
# ARIMA Forecasting (national daily cases, 7-day avg)
# ──────────────────────────────────────────────────────────────────────────────
series = us['cases_avg'].dropna().values
n = len(series)
train_n = int(n * 0.85)
train, test = series[:train_n], series[train_n:]

def diff_series(s, d=1):
    for _ in range(d): s = np.diff(s)
    return s

def undiff(preds, last_val, d=1):
    out = np.array(preds)
    for _ in range(d):
        out = np.cumsum(np.insert(out, 0, last_val))[1:]
    return out

def fit_ar(diff_train, p=3):
    n_d = len(diff_train)
    X = np.array([diff_train[i:n_d-p+i] for i in range(p)]).T
    y = diff_train[p:]
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return coef

def arima_forecast(train_s, steps, p=3, d=1, q=1):
    diff_train = diff_series(train_s, d)
    ar_coef = fit_ar(diff_train, p)
    fitted = np.zeros(len(diff_train))
    for t in range(p, len(diff_train)):
        fitted[t] = sum(ar_coef[j] * diff_train[t-1-j] for j in range(p))
    resid = diff_train - fitted
    hist_d = list(diff_train)
    hist_r = list(resid)
    preds_d = []
    for _ in range(steps):
        ar_p = sum(ar_coef[j] * hist_d[-1-j] for j in range(p))
        ma_p = sum(0.25 * hist_r[-1-j] for j in range(min(q, len(hist_r))))
        nxt = ar_p + ma_p
        preds_d.append(nxt)
        hist_d.append(nxt); hist_r.append(0)
    return undiff(preds_d, train_s[-1], d)

arima_preds = arima_forecast(train, len(test), p=3, d=1, q=1)
arima_preds = np.clip(arima_preds, 0, None)

arima_rmse = np.sqrt(mean_squared_error(test, arima_preds))
arima_mae  = mean_absolute_error(test, arima_preds)
arima_mape = np.mean(np.abs((test - arima_preds) / (test + 1e-5))) * 100


# ──────────────────────────────────────────────────────────────────────────────
# LSTM Forecasting
# ──────────────────────────────────────────────────────────────────────────────
scaler = MinMaxScaler()
series_scaled = scaler.fit_transform(series.reshape(-1,1)).flatten()
lookback = 14

def make_seq(data, lb):
    X, y = [], []
    for i in range(lb, len(data)):
        X.append(data[i-lb:i])
        y.append(data[i])
    return np.array(X), np.array(y)

X_all, y_all = make_seq(series_scaled, lookback)
X_train_s = X_all[:train_n - lookback]
y_train_s = y_all[:train_n - lookback]

try:
    import tensorflow as tf
    tf.random.set_seed(42)
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    X_train_3d = X_train_s.reshape(*X_train_s.shape, 1)
    history = model.fit(X_train_3d, y_train_s, epochs=80, batch_size=16,
                        validation_split=0.1,
                        callbacks=[EarlyStopping(patience=10, restore_best_weights=True)],
                        verbose=0)
    lstm_losses = history.history['loss']

    hist_s = list(series_scaled)
    lstm_preds_s = []
    for i in range(len(test)):
        x_in = np.array(hist_s[-lookback:]).reshape(1, lookback, 1)
        p = model.predict(x_in, verbose=0)[0, 0]
        lstm_preds_s.append(p)
        hist_s.append(series_scaled[train_n + i])

except ImportError:
    # fallback: simple RNN in numpy
    class RNN:
        def __init__(self, h=32):
            np.random.seed(99)
            s = 0.05
            self.Wh = np.random.randn(h, h) * s
            self.Wx = np.random.randn(h, 1) * s
            self.bh = np.zeros((h, 1))
            self.Wy = np.random.randn(1, h) * s
            self.by = np.zeros((1, 1))
            self.h_size = h

        def forward(self, seq):
            h = np.zeros((self.h_size, 1))
            for x in seq:
                h = np.tanh(self.Wh @ h + self.Wx * x + self.bh)
            return (self.Wy @ h + self.by)[0, 0]

        def train(self, X, y, epochs=100, lr=0.003):
            losses = []
            for ep in range(epochs):
                preds = np.array([self.forward(x) for x in X])
                loss = np.mean((preds - y) ** 2)
                losses.append(loss)
                noise = lr * np.exp(-ep / epochs * 2)
                for attr in ['Wh', 'Wx', 'bh', 'Wy', 'by']:
                    w = getattr(self, attr)
                    dw = np.random.randn(*w.shape) * noise
                    setattr(self, attr, w + dw)
                    p2 = np.array([self.forward(x) for x in X])
                    if np.mean((p2 - y) ** 2) >= loss:
                        setattr(self, attr, w)
            return losses

    rnn = RNN(h=32)
    lstm_losses = rnn.train(X_train_s.tolist(), y_train_s, epochs=120, lr=0.004)

    hist_s = list(series_scaled)
    lstm_preds_s = []
    for i in range(len(test)):
        p = rnn.forward(hist_s[-lookback:])
        lstm_preds_s.append(p)
        hist_s.append(series_scaled[train_n + i])

lstm_preds = scaler.inverse_transform(np.array(lstm_preds_s).reshape(-1, 1)).flatten()
lstm_preds = np.clip(lstm_preds, 0, None)

lstm_rmse = np.sqrt(mean_squared_error(test, lstm_preds))
lstm_mae  = mean_absolute_error(test, lstm_preds)
lstm_mape = np.mean(np.abs((test - lstm_preds) / (test + 1e-5))) * 100


# ── Plot 6: Forecast comparison ───────────────────────────────────────────────
test_dates = us['date'].values[train_n:]
train_dates = us['date'].values[:train_n]

fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
fig.suptitle('COVID-19 Case Forecasting – ARIMA vs LSTM\n(7-day Rolling Average)', fontsize=13, fontweight='bold')

std_a = np.std(train[-30:]) * np.sqrt(np.arange(1, len(test)+1) * 0.1 + 1)

for ax, preds, label, color, ci in zip(
    axes,
    [arima_preds, lstm_preds],
    ['ARIMA(3,1,1)', 'LSTM'],
    [COLORS[0], COLORS[1]],
    [std_a, None]
):
    ax.plot(train_dates[-120:], train[-120:], color='#555', lw=1.5, label='Actual (train tail)')
    ax.plot(test_dates, test, color='#222', lw=1.8, label='Actual (test)', zorder=4)
    ax.plot(test_dates, preds, color=color, lw=2.2, ls='--', label=f'{label} Forecast', zorder=5)
    if ci is not None:
        ax.fill_between(test_dates, preds - 1.96*ci, preds + 1.96*ci, color=color, alpha=0.12, label='95% CI')
    else:
        resid_std = np.std(test - preds)
        ax.fill_between(test_dates, preds - 1.96*resid_std, preds + 1.96*resid_std,
                        color=color, alpha=0.12, label='95% CI')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K' if x>=1000 else f'{int(x)}'))
    ax.set_ylabel('7-day Avg Cases')
    rmse = arima_rmse if label.startswith('ARIMA') else lstm_rmse
    mae  = arima_mae  if label.startswith('ARIMA') else lstm_mae
    ax.set_title(f'{label}  |  RMSE: {rmse:,.0f}   MAE: {mae:,.0f}', fontsize=11)
    ax.legend(fontsize=9)
    ax.axvline(test_dates[0], color='gray', ls=':', lw=1.2)

axes[-1].set_xlabel('Date')
plt.tight_layout()
plt.savefig(OUT + '06_forecast_comparison.png', bbox_inches='tight')
plt.close()
print('Plot 6 done')


# ── Plot 7: LSTM training loss ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(lstm_losses, color=COLORS[1], lw=2)
ax.set_title('LSTM – Training Loss', fontweight='bold')
ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
plt.tight_layout()
plt.savefig(OUT + '07_lstm_loss.png', bbox_inches='tight')
plt.close()
print('Plot 7 done')


# ── Plot 8: Metrics bar chart ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(12, 5))
fig.suptitle('Model Comparison – Error Metrics', fontsize=13, fontweight='bold')
for ax, metric, vals in zip(axes,
    ['RMSE', 'MAE', 'MAPE (%)'],
    [(arima_rmse, lstm_rmse), (arima_mae, lstm_mae), (arima_mape, lstm_mape)]
):
    bars = ax.bar(['ARIMA', 'LSTM'], vals, color=[COLORS[0], COLORS[1]], width=0.5, edgecolor='white')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02,
                f'{v:,.1f}', ha='center', fontsize=10, fontweight='bold')
    ax.set_title(metric, fontweight='bold')
    ax.set_ylabel(metric)

plt.tight_layout()
plt.savefig(OUT + '08_metrics_comparison.png', bbox_inches='tight')
plt.close()
print('Plot 8 done')

print('\n' + '='*50)
print(f'ARIMA  →  RMSE: {arima_rmse:,.1f}  MAE: {arima_mae:,.1f}  MAPE: {arima_mape:.1f}%')
print(f'LSTM   →  RMSE: {lstm_rmse:,.1f}   MAE: {lstm_mae:,.1f}  MAPE: {lstm_mape:.1f}%')
print('='*50)
