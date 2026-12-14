"""Fetch public inputs: S&P 500 constituents (Wikipedia) and daily prices/volume (Yahoo via yfinance)."""
import io, ssl, urllib.request, certifi, pandas as pd, yfinance as yf

def main():
    req = urllib.request.Request("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                                 headers={"User-Agent": "Mozilla/5.0 research-script"})
    t = pd.read_html(io.StringIO(urllib.request.urlopen(req, context=ssl.create_default_context(cafile=certifi.where())).read().decode()))[0]
    t = t[["Symbol", "Security", "GICS Sector", "GICS Sub-Industry", "Date added"]]
    t.to_csv("data/sp500_constituents.csv", index=False)
    syms = [s.replace(".", "-") for s in t["Symbol"]] + ["SPY"]
    px = yf.download(syms, start="2012-01-01", end="2026-12-12", auto_adjust=True, progress=False, threads=True)
    px["Close"].to_parquet("data/close.parquet")
    px["Volume"].to_parquet("data/volume.parquet")
    print(px["Close"].shape, px["Close"].index.min(), px["Close"].index.max())

if __name__ == "__main__":
    main()
