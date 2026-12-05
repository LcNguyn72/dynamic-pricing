"""Describe verified UCI 352 / full M5 sources before any model preprocessing.

Run with the experiment environment. This does not modify prepared panels,
remove outliers, fill missing values, or fit/select any forecasting model.
"""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/report_revision_support/raw_eda'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUT / 'mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

RAW = ROOT / 'final_system/runtime/raw'
BLUE, ORANGE, TEAL = '#24577b', '#bd6936', '#33877b'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'savefig.facecolor': 'white'})


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def save(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=220, bbox_inches='tight')
    fig.savefig(OUT / (name + '.svg'), bbox_inches='tight')
    plt.close(fig)


def export(frame, name):
    frame.to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig')


def dist(ax, values, name, unit, signed=False):
    arr = np.asarray(values, dtype=float).ravel()
    assert np.isfinite(arr).all(), 'Do not silently exclude missing/nonfinite raw values'
    transformed = np.sign(arr) * np.log10(1 + np.abs(arr)) if signed else np.log10(1 + arr)
    counts, edges = np.histogram(transformed, bins=70)
    assert int(counts.sum()) == arr.size
    ax.stairs(counts, edges, fill=True, color=BLUE, alpha=.88)
    ax.set_yscale('log')
    ax.set_ylabel('Số quan sát (thang log)')
    ax.set_xlabel(('sign(x) × log₁₀(1 + |x|)' if signed else 'log₁₀(1 + x)') + f'; x tính bằng {unit}')
    ax.set_title(name)
    ax.grid(axis='y', alpha=.16)
    ax.text(.97, .94, f'n = {arr.size:,}\nMin = {arr.min():,.2f}\nMax = {arr.max():,.2f}',
            transform=ax.transAxes, va='top', ha='right', fontsize=9)
    return pd.DataFrame({'left_transformed': edges[:-1], 'right_transformed': edges[1:], 'count': counts})


def uci():
    path = RAW / 'online_retail/Online Retail.xlsx'
    print('Reading complete original UCI workbook', flush=True)
    df = pd.read_excel(path, engine='openpyxl')
    q, p = df.Quantity, df.UnitPrice
    cancellation = df.InvoiceNo.astype(str).str.upper().str.startswith('C')
    duplicate = df.duplicated(keep='first')
    dates = pd.to_datetime(df.InvoiceDate, errors='raise')
    stats = {'rows': len(df), 'columns': len(df.columns), 'sku': int(df.StockCode.nunique()),
             'invoices': int(df.InvoiceNo.nunique()), 'countries': int(df.Country.nunique()),
             'date_start': str(dates.min()), 'date_end': str(dates.max()),
             'quantity_negative': int((q < 0).sum()), 'quantity_zero': int((q == 0).sum()),
             'price_negative': int((p < 0).sum()), 'price_zero': int((p == 0).sum()),
             'cancellation_rows': int(cancellation.sum()), 'exact_duplicate_extra_rows': int(duplicate.sum()),
             'missing': {c: int(v) for c, v in df.isna().sum().items()},
             'quantity_quantiles': {str(k): float(v) for k, v in q.quantile([0,.25,.5,.75,.95,.99,1]).items()},
             'price_quantiles': {str(k): float(v) for k, v in p.quantile([0,.25,.5,.75,.95,.99,1]).items()}}
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), layout='constrained')
    export(dist(axes[0], q, 'a  Số lượng trên từng dòng giao dịch gốc', 'sản phẩm', True), 'uci_raw_quantity_hist')
    export(dist(axes[1], p, 'b  Đơn giá trên từng dòng giao dịch gốc', 'GBP', True), 'uci_raw_price_hist')
    save(fig, 'uci_raw_distribution')

    work = pd.DataFrame({'month': dates.dt.to_period('M').dt.to_timestamp(), 'quantity': q,
                         'positive_units': q.clip(lower=0), 'negative_abs': -q.clip(upper=0),
                         'price': p, 'cancellation': cancellation})
    monthly = work.groupby('month').agg(rows=('quantity','size'), positive_units=('positive_units','sum'),
                 negative_units_abs=('negative_abs','sum'), median_price=('price','median'),
                 cancellation_rows=('cancellation','sum')).reset_index()
    export(monthly, 'uci_raw_monthly')
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.0), sharex=True, layout='constrained')
    axes[0].bar(monthly.month, monthly.rows, width=22, color=BLUE)
    axes[0].set_ylabel('Dòng giao dịch'); axes[0].set_title('a  Mật độ ghi nhận theo tháng')
    axes[1].plot(monthly.month, monthly.positive_units, '-o', color=BLUE, label='Tổng số lượng dương')
    axes[1].plot(monthly.month, monthly.negative_units_abs, '-s', color=ORANGE, label='Trị tuyệt đối số lượng âm')
    axes[1].set_ylabel('Sản phẩm'); axes[1].set_title('b  Tách số lượng dương và âm'); axes[1].legend(fontsize=9)
    axes[2].plot(monthly.month, monthly.median_price, '-o', color=TEAL)
    axes[2].set_ylabel('GBP / sản phẩm'); axes[2].set_title('c  Trung vị đơn giá ghi nhận')
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%m/%Y'))
    axes[2].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    for ax in axes: ax.grid(axis='y', alpha=.2)
    save(fig, 'uci_raw_time')

    missing = df.isna().sum().sort_values(ascending=True)
    checks = pd.Series({'Số lượng âm': stats['quantity_negative'], 'Số lượng bằng 0': stats['quantity_zero'],
                        'Đơn giá âm': stats['price_negative'], 'Đơn giá bằng 0': stats['price_zero'],
                        'Hóa đơn bắt đầu bằng C': stats['cancellation_rows'],
                        'Dòng trùng dư': stats['exact_duplicate_extra_rows']})
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), layout='constrained')
    for ax, series, title in [(axes[0], missing, 'a  Số ô thiếu theo thuộc tính'),
                              (axes[1], checks, 'b  Các dấu hiệu cần xem xét trước xử lý')]:
        ax.barh(series.index, series.values, color=BLUE)
        ax.set_xlim(0, max(1,series.max())*1.32); ax.set_title(title); ax.set_xlabel('Số dòng')
        for i, v in enumerate(series): ax.text(v+max(1,series.max())*.015, i, f'{v:,} ({100*v/len(df):.2f}%)', va='center',fontsize=9)
        ax.grid(axis='x',alpha=.15)
    save(fig, 'uci_raw_quality')
    export(pd.DataFrame({'field': missing.index, 'missing': missing.values}), 'uci_raw_missing')
    export(pd.DataFrame({'check': checks.index, 'rows': checks.values}), 'uci_raw_checks')
    return stats


def m5():
    print('Reading complete original M5 files', flush=True)
    base = RAW / 'm5'
    sales = pd.read_csv(base / 'sales_train_evaluation.csv')
    days = [c for c in sales if c.startswith('d_')]
    assert days == [f'd_{i}' for i in range(1,1942)]
    values = sales[days].to_numpy(dtype=np.int32)
    assert np.isfinite(values).all() and (values >= 0).all()
    calendar = pd.read_csv(base / 'calendar.csv', parse_dates=['date'])
    prices = pd.read_csv(base / 'sell_prices.csv', dtype={'item_id':'category','store_id':'category'})
    assert prices.sell_price.notna().all() and (prices.sell_price >= 0).all()
    stats = {'series': len(sales), 'items': int(sales.item_id.nunique()), 'stores': int(sales.store_id.nunique()),
             'states': int(sales.state_id.nunique()), 'departments': int(sales.dept_id.nunique()),
             'categories': int(sales.cat_id.nunique()), 'days': len(days), 'daily_cells': int(values.size),
             'zero_cells': int((values == 0).sum()), 'sales_columns': len(sales.columns),
             'sales_missing_cells': int(sales.isna().sum().sum()),
             'sales_duplicate_keys': int(sales.duplicated(['item_id','store_id']).sum()),
             'price_rows': len(prices), 'price_weeks': int(prices.wm_yr_wk.nunique()),
             'price_duplicate_keys': int(prices.duplicated(['item_id','store_id','wm_yr_wk']).sum()),
             'price_zero_rows': int((prices.sell_price == 0).sum()),
             'price_min': float(prices.sell_price.min()), 'price_median': float(prices.sell_price.median()),
             'price_max': float(prices.sell_price.max()), 'quantity_max': int(values.max()),
             'calendar_rows': len(calendar), 'calendar_missing': {c:int(v) for c,v in calendar.isna().sum().items()}}
    dates = calendar.set_index('d').loc[days].reset_index()
    stats.update(sales_start=str(dates.date.min().date()), sales_end=str(dates.date.max().date()),
                 calendar_start=str(calendar.date.min().date()), calendar_end=str(calendar.date.max().date()))
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), layout='constrained')
    export(dist(axes[0], values, 'a  Lượng bán theo sản phẩm–cửa hàng–ngày', 'sản phẩm'), 'm5_raw_quantity_hist')
    export(dist(axes[1], prices.sell_price, 'b  Giá ghi nhận theo sản phẩm–cửa hàng–tuần Walmart', 'USD'), 'm5_raw_price_hist')
    save(fig, 'm5_raw_distribution')

    # Audit price availability without filling missing entries or expanding all raw
    # records into a permanently stored daily long table.
    keys = sales.store_id.astype(str) + '|' + sales.item_id.astype(str)
    pivot = prices.assign(key=prices.store_id.astype(str)+'|'+prices.item_id.astype(str)).pivot(
        index='key',columns='wm_yr_wk',values='sell_price').reindex(keys)
    covered = np.zeros(len(days), dtype=np.int32)
    zero_priced = zero_unpriced = priced_cells = 0
    for week, indexes in dates.groupby('wm_yr_wk',sort=False).indices.items():
        flags = pivot[week].notna().to_numpy() if week in pivot else np.zeros(len(sales),dtype=bool)
        ix = np.asarray(indexes)
        covered[ix] = int(flags.sum())
        zero_priced += int((values[flags][:,ix] == 0).sum())
        zero_unpriced += int((values[~flags][:,ix] == 0).sum())
        priced_cells += int(flags.sum()*len(ix))
    stats.update(priced_daily_cells=priced_cells, unpriced_daily_cells=int(values.size-priced_cells),
                 zero_priced_cells=zero_priced, zero_unpriced_cells=zero_unpriced)
    assert zero_priced+zero_unpriced == stats['zero_cells']
    daily = pd.DataFrame({'date':dates.date,'total_units':values.sum(axis=0,dtype=np.int64),
                          'zero_series':(values==0).sum(axis=0),'priced_series':covered})
    price_time = prices.groupby('wm_yr_wk',observed=True).agg(median_price=('sell_price','median'),
                      price_records=('sell_price','size')).reset_index().merge(
                          calendar.groupby('wm_yr_wk').date.min().reset_index(),on='wm_yr_wk',validate='one_to_one').sort_values('date')
    export(daily,'m5_raw_daily'); export(price_time,'m5_raw_weekly_prices')
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.0), sharex=True, layout='constrained')
    axes[0].plot(daily.date,daily.total_units,color=BLUE,lw=.7);axes[0].set_title('a  Tổng lượng bán của toàn bộ 30.490 chuỗi mỗi ngày');axes[0].set_ylabel('Sản phẩm / ngày')
    axes[1].plot(price_time.date,price_time.median_price,color=TEAL,lw=1.1);axes[1].set_title('b  Trung vị giá của các bản ghi có giá trong từng tuần Walmart');axes[1].set_ylabel('USD / sản phẩm')
    axes[2].plot(daily.date,100*daily.priced_series/len(sales),color=ORANGE);axes[2].set_title('c  Độ phủ giá khi ghép lịch với nguồn giá gốc');axes[2].set_ylabel('Chuỗi có giá (%)');axes[2].set_ylim(0,105)
    axes[2].xaxis.set_major_locator(mdates.YearLocator());axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    for ax in axes:ax.grid(axis='y',alpha=.18)
    save(fig,'m5_raw_time')

    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), layout='constrained')
    bins = [zero_priced,zero_unpriced,int(values.size-stats['zero_cells'])]
    labels = ['Lượng bán 0, có giá','Lượng bán 0, không có giá','Lượng bán dương']
    axes[0].barh(labels,bins,color=[BLUE,ORANGE,TEAL]);axes[0].set_title('a  Lượng bán bằng 0 và tình trạng có giá tại cùng ngày')
    axes[0].set_xlim(0,max(bins)*1.35);axes[0].set_xlabel('Số quan sát sản phẩm–cửa hàng–ngày')
    for i,n in enumerate(bins):axes[0].text(n+max(bins)*.015,i,f'{n:,}\n({100*n/values.size:.2f}%)',va='center',fontsize=9)
    prop = pd.DataFrame({'store':sales.store_id,'zero_pct':100*(values==0).sum(axis=1)/len(days)}).groupby('store').zero_pct.mean().sort_index()
    axes[1].bar(prop.index,prop.values,color=BLUE);axes[1].set_title('b  Tỷ lệ lượng bán bằng 0 theo cửa hàng');axes[1].set_ylabel('Quan sát bằng 0 (%)');axes[1].set_ylim(0,100)
    for i,n in enumerate(prop):axes[1].text(i,n+1,f'{n:.1f}',ha='center',fontsize=9)
    for ax in axes:ax.grid(axis='y' if ax==axes[1] else 'x',alpha=.15)
    save(fig,'m5_raw_quality')
    export(pd.DataFrame({'class':labels,'cells':bins}),'m5_raw_zero_price_status')
    export(prop.reset_index(),'m5_raw_zero_by_store')
    return stats


def main():
    protocol=json.loads((ROOT/'final_system/configs/protocol_v2.json').read_text())['datasets']
    files={RAW/'online_retail/Online Retail.xlsx':protocol['uci_online_retail']['source_sha256']}
    for name,key in [('sales_train_evaluation.csv','sales_sha256'),('sell_prices.csv','price_sha256'),('calendar.csv','calendar_sha256')]:
        files[RAW/'m5'/name]=protocol['m5'][key]
    actual={str(p.relative_to(ROOT)):sha(p) for p in files}
    assert all(actual[str(p.relative_to(ROOT))]==h for p,h in files.items()), 'Raw source identity mismatch'
    result={'scope':'full raw sources before cleaning; no outlier removal or imputation',
            'sha256':actual,'uci':uci(),'m5':m5()}
    (OUT/'raw_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
