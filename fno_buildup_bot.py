import os
import io
import zipfile
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from huggingface_hub import HfApi, hf_hub_download

# ==============================================================================
# 🔐 CREDENTIALS & CONFIG
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
def now_ist() -> datetime:
    return datetime.now(IST).replace(tzinfo=None)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = str(os.environ.get("TELEGRAM_CHAT_ID", "475421574"))

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_DATASET_REPO = "avik1289/phoenix-market-data"

BUILDUP_CSV_FILE = "fno_30d_buildup_history.csv"

# ==============================================================================
# ☁️ HUGGING FACE CLOUD SYNC & TELEGRAM DOCUMENT SENDER
# ==============================================================================
def sync_csv_from_hf():
    if not HF_TOKEN:
        return
    try:
        hf_hub_download(
            repo_id=HF_DATASET_REPO, filename=BUILDUP_CSV_FILE, repo_type="dataset",
            token=HF_TOKEN, local_dir=".", force_download=True
        )
        print(f"☁️ Downloaded {BUILDUP_CSV_FILE}")
    except Exception as e:
        print(f"ℹ️ Starting fresh {BUILDUP_CSV_FILE} ({e})")

def sync_csv_to_hf():
    if not HF_TOKEN or not os.path.exists(BUILDUP_CSV_FILE):
        return
    try:
        HfApi(token=HF_TOKEN).upload_file(
            path_or_fileobj=BUILDUP_CSV_FILE, path_in_repo=BUILDUP_CSV_FILE,
            repo_id=HF_DATASET_REPO, repo_type="dataset",
            commit_message=f"F&O Buildup 30D Sync [{now_ist().strftime('%Y-%m-%d %H:%M IST')}]"
        )
        print(f"☁️ Uploaded {BUILDUP_CSV_FILE}")
    except Exception as e:
        print(f"⚠️ HF Upload Error: {e}")

def send_telegram_document(file_path: str, caption: str):
    if not TELEGRAM_BOT_TOKEN or not os.path.exists(file_path):
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendDocument"
    try:
        with open(file_path, "rb") as f:
            r = requests.post(
                url,
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1000]},
                files={"document": (os.path.basename(file_path), f)},
                timeout=30
            )
        print("TG Document Status:", r.status_code)
    except Exception as e:
        print(f"Telegram Document Error: {e}")

# ==============================================================================
# 📊 NSE F&O BHAVCOPY PARSER: LONG BUILDUP (>3% Price, >5% OI) & SHORT BUILDUP
# ==============================================================================
def fetch_latest_fo_buildup(days_back: int = 5):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Referer": "https://www.nseindia.com/"}

    for i in range(days_back):
        dt = now_ist().date() - timedelta(days=i)
        if dt.weekday() >= 5:
            continue

        dt_str = dt.strftime("%Y-%m-%d")
        ymd = dt.strftime("%Y%m%d")
        url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"

        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code != 200:
                continue

            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                fo_df = pd.read_csv(z.open(z.namelist()[0]))

            stf = fo_df[fo_df['FinInstrmTp'] == 'STF'].copy()
            if stf.empty:
                continue

            stf['XpryDt_dt'] = pd.to_datetime(stf['XpryDt'], errors='coerce')
            stf = stf.sort_values('XpryDt_dt')

            # সব এক্সপায়ারির সম্মিলিত Open Interest এবং Change in OI
            oi_agg = stf.groupby('TckrSymb', as_index=False).agg(
                Total_OI=('OpnIntrst', 'sum'),
                Chg_in_OI=('ChngInOpnIntrst', 'sum')
            )
            oi_agg['Prev_OI'] = oi_agg['Total_OI'] - oi_agg['Chg_in_OI']
            oi_agg['OI_Chg_%'] = np.where(
                oi_agg['Prev_OI'] > 0,
                (oi_agg['Chg_in_OI'] / oi_agg['Prev_OI']) * 100.0,
                0.0
            )

            # Near-month ফিউচার কন্ট্রাক্টের প্রাইস পরিবর্তন (%)
            near_fut = stf.drop_duplicates(subset=['TckrSymb'], keep='first').copy()
            near_fut['Price_Chg_%'] = np.where(
                near_fut['PrvsClsgPric'] > 0,
                ((near_fut['ClsPric'] - near_fut['PrvsClsgPric']) / near_fut['PrvsClsgPric']) * 100.0,
                0.0
            )

            merged = near_fut[['TckrSymb', 'ClsPric', 'Price_Chg_%']].merge(
                oi_agg[['TckrSymb', 'OI_Chg_%', 'Total_OI', 'Chg_in_OI']], on='TckrSymb', how='inner'
            )

            records = []
            for _, row in merged.iterrows():
                sym = str(row['TckrSymb']).strip()
                p_chg = round(float(row['Price_Chg_%']), 2)
                o_chg = round(float(row['OI_Chg_%']), 2)
                cls_p = round(float(row['ClsPric']), 2)

                # শুধু Long Buildup (Price > +3% & OI > +5%) এবং Short Buildup (Price < -3% & OI > +5%)
                if p_chg > 3.0 and o_chg > 5.0:
                    buildup_type = "LONG_BUILDUP"
                elif p_chg < -3.0 and o_chg > 5.0:
                    buildup_type = "SHORT_BUILDUP"
                else:
                    continue

                records.append({
                    "Trade_Date": dt_str,
                    "Symbol": sym,
                    "Buildup_Type": buildup_type,
                    "Fut_Close": cls_p,
                    "Price_Chg_%": p_chg,
                    "OI_Chg_%": o_chg,
                    "Change_in_OI": int(row['Chg_in_OI']),
                    "Total_Cumulative_OI": int(row['Total_OI'])
                })

            return dt_str, pd.DataFrame(records)
        except Exception as e:
            print(f"Parse Error ({dt_str}): {e}")

    return None, pd.DataFrame()

def run_fno_buildup_bot():
    sync_csv_from_hf()
    latest_dt, today_df = fetch_latest_fo_buildup(days_back=5)

    if not latest_dt:
        print("❌ F&O Bhavcopy পাওয়া যায়নি।")
        return

    if os.path.exists(BUILDUP_CSV_FILE):
        try:
            old_df = pd.read_csv(BUILDUP_CSV_FILE)
            old_df = old_df[old_df["Trade_Date"] != latest_dt]
            combined = pd.concat([old_df, today_df], ignore_index=True)
        except Exception:
            combined = today_df
    else:
        combined = today_df

    # বিগত ৩০ ট্রেডিং দিনের ডেটা রাখবে
    if not combined.empty:
        unique_dts = sorted(combined["Trade_Date"].astype(str).unique())
        if len(unique_dts) > 30:
            combined = combined[combined["Trade_Date"].astype(str) >= unique_dts[-30]]
        combined = combined.sort_values(
            ["Trade_Date", "Buildup_Type", "OI_Chg_%"], ascending=[False, True, False]
        )
        combined.to_csv(BUILDUP_CSV_FILE, index=False)
    else:
        pd.DataFrame(columns=[
            "Trade_Date", "Symbol", "Buildup_Type", "Fut_Close",
            "Price_Chg_%", "OI_Chg_%", "Change_in_OI", "Total_Cumulative_OI"
        ]).to_csv(BUILDUP_CSV_FILE, index=False)

    sync_csv_to_hf()

    long_cnt = len(today_df[today_df["Buildup_Type"] == "LONG_BUILDUP"]) if not today_df.empty else 0
    short_cnt = len(today_df[today_df["Buildup_Type"] == "SHORT_BUILDUP"]) if not today_df.empty else 0

    caption = (
        f"📈📉 F&O 30-Day Long & Short Buildup [{latest_dt}]\n"
        f"🟢 Long Buildup (Price >+3%, OI >+5%): {long_cnt} stocks\n"
        f"🔴 Short Buildup (Price <-3%, OI >+5%): {short_cnt} stocks"
    )
    send_telegram_document(BUILDUP_CSV_FILE, caption=caption)

if __name__ == "__main__":
    run_fno_buildup_bot()
