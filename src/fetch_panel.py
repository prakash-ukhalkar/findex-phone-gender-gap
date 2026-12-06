"""Download economy-year panel controls (World Development Indicators) for the reform test."""
import json
import time
import urllib.request

import pandas as pd

import config as cfg

IND = {"NY.GDP.PCAP.PP.KD": "gdp_pcap_ppp", "SL.TLF.CACT.FE.ZS": "lfp_f", "SL.TLF.CACT.MA.ZS": "lfp_m",
       "SG.GEN.PARL.ZS": "parl", "IT.CEL.SETS.P2": "mobile_subs"}
OUT = cfg.RAW_DIR / "wdi_panel" / "wdi_panel.csv"


def get(url, tries=6):
    for i in range(tries):
        try:
            return json.load(urllib.request.urlopen(url, timeout=90))
        except Exception:
            time.sleep(5 * (i + 1))
    raise RuntimeError(url)


def main():
    out = []
    for code, name in IND.items():
        rows, page = [], 1
        while True:
            r = get(f"https://api.worldbank.org/v2/country/all/indicator/{code}?format=json&date=2009:2024&per_page=1000&page={page}")
            rows += [(x["countryiso3code"], int(x["date"]), x["value"]) for x in r[1] if x["countryiso3code"]]
            if page >= r[0]["pages"]:
                break
            page += 1
        out.append(pd.DataFrame(rows, columns=["code", "year", name]).set_index(["code", "year"]))
        print(code, "ok")
    pd.concat(out, axis=1).reset_index().to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
