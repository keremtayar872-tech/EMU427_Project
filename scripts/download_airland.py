import argparse, os, urllib.request

BASE_URL = "https://" + "people.brunel.ac.uk/~mastjjb/jeb/orlib/files"

def download_all(output_dir="data"):
    os.makedirs(output_dir, exist_ok=True)
    for idx in range(1, 14):
        fname = f"airland{idx}.txt"
        req = urllib.request.Request(f"{BASE_URL}/{fname}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, open(os.path.join(output_dir, fname), "wb") as out:
            out.write(resp.read())
        print(f"[OK] {fname}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="data")
    download_all(p.parse_args().output_dir)
