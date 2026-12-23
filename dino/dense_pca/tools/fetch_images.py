"""Download the photos of the dense-feature figures from Wikimedia Commons and write the image lists for run_pca.py.

    python tools/fetch_images.py --out photos                  all four sets
    python tools/fetch_images.py --out photos --sets horses    one set
    python tools/fetch_images.py --credits CREDITS.md          no download: write the table of authors, licences and sources

data/paper_images.json names the exact file (rendition) that each crop box refers to. Every file is compared with the MD5
sum and the pixel size given there; one that does not match is deleted and reported. Files that are already in the folder
and match are not fetched again. The licences of the photos apply to whatever you do with them; see CREDITS.md."""
import argparse
import hashlib
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

LIST = Path(__file__).resolve().parents[1] / "data" / "paper_images.json"
AGENT = "dense-pca-image-fetcher/1.0 (research code; python-urllib)"


def problem(path, entry, any_encoding=False):
    """None, or what is wrong with the local file"""
    try:
        with Image.open(path) as im:
            size = im.size
    except OSError:
        return "not a readable picture"
    if size != (entry["width"], entry["height"]):
        return f"{size[0]} x {size[1]} px, expected {entry['width']} x {entry['height']}"
    if hashlib.md5(path.read_bytes()).hexdigest() != entry["md5"] and not any_encoding:
        return "right pixel size, but another MD5 sum"
    return None


def download(url, path, opener, agent, tries=3):
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or not (u.hostname or "").endswith(".wikimedia.org"):
        raise ValueError(f"not a Wikimedia address: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": agent})
    for k in range(tries):
        try:
            with opener(request, timeout=120) as r:
                part = path.with_name(path.name + ".part")
                part.write_bytes(r.read())
                part.replace(path)
            return
        except urllib.error.HTTPError as e:                            # asked to slow down
            if e.code not in (429, 503) or k == tries - 1:
                raise
            wait = str(e.headers.get("Retry-After") or "")
            time.sleep(min(int(wait), 600) if wait.isdigit() else 60)


def fetch(sets, out, opener=urllib.request.urlopen, pause=2., agent=AGENT, any_encoding=False):
    """Fill the folder `out` and write out/<set>.json for run_pca.py. A list holds the photos that are there. -> problems"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    wrong, asked = [], False
    for name, entries in sets.items():
        rows = []
        for e in entries:
            if not e.get("url"):
                wrong.append(f"{e['id']}: not available from a public source; supply your own")
                continue
            path = out / e["file"]
            try:
                if not path.exists() or problem(path, e, any_encoding):
                    if asked:
                        time.sleep(pause)
                    asked = True
                    download(e["url"], path, opener, agent)
                bad = problem(path, e, any_encoding)
                if bad:
                    path.unlink()
            except (OSError, ValueError, http.client.HTTPException) as error:        # no connection, HTTP errors, broken off
                bad = f"{type(error).__name__}: {error}"
            if bad:
                wrong.append(f"{e['id']}: {bad}  ({e['page']})")
            else:
                rows.append({k: e[k] for k in ("id", "role", "box")} | {"path": e["file"]})
            print(f"{name} {e['id']}: {bad or 'ok'}", flush=True)
        (out / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"written: {out / name}.json ({len(rows)} of {len(entries)} photos)")
    return wrong


def credits(sets):
    """-> CREDITS.md"""
    t = ["# Photo credits", "",
         "The photos of the dense-feature figures. They are not part of this package; `tools/fetch_images.py` downloads them.",
         "This table is generated from `data/paper_images.json` with `python tools/fetch_images.py --credits CREDITS.md`.", "",
         "In the paper the photos are cropped, partly padded with the colour of their border, and resized; number plates are",
         "pixelated in D02, D03, D04 and D05. The colour maps are computed from the photos.", ""]
    for name, entries in sets.items():
        t += [f"## {name.replace('_', ' ').capitalize()}", "", "| id | photo and source page | author | licence |", "|---|---|---|---|"]
        for e in entries:
            if not e.get("url"):
                t.append(f"| {e['id']} | not available from a public source; supply your own | | |")
                continue
            page = e["page"].replace("(", "%28").replace(")", "%29")
            who = e["author"] + (f". Attribution asked for on the page: {e['attribution']}" if e.get("attribution") else "")
            licence = f"[{e['licence']}]({e['licence_url']})" if e["licence_url"] else f"{e['licence']} (see the source page)"
            t.append(f"| {e['id']} | [{e['title']}]({page}) | {who} | {licence}{'; ' + e['note'] if e.get('note') else ''} |")
        t.append("")
    return "\n".join(t)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="folder for the photos and the lists")
    ap.add_argument("--list", default=LIST, help="image list (default: data/paper_images.json)")
    ap.add_argument("--sets", help="comma list of sets (default: all)")
    ap.add_argument("--pause", type=float, default=2., help="seconds between two downloads (default 2)")
    ap.add_argument("--user-agent", default=AGENT, help="how the script presents itself to the server")
    ap.add_argument("--any-encoding", action="store_true", help="accept a file with the right pixel size but another MD5 sum "
                    "(Commons may have made the rendition anew; the crop box still fits)")
    ap.add_argument("--credits", metavar="FILE", help="write the credits table to FILE and stop")
    a = ap.parse_args(argv)
    sets = json.loads(Path(a.list).read_text(encoding="utf-8"))["sets"]
    if a.sets:
        if set(a.sets.split(",")) - set(sets):
            ap.error(f"--sets: {', '.join(sets)}")
        sets = {n: sets[n] for n in a.sets.split(",")}
    if a.credits:
        Path(a.credits).write_text(credits(sets), encoding="utf-8")
        return
    if not a.out:
        ap.error("--out is needed")
    wrong = fetch(sets, a.out, pause=a.pause, agent=a.user_agent, any_encoding=a.any_encoding)
    if wrong:
        raise SystemExit("\n".join(["", "Not usable:"] + wrong + ["", "Do not fit on a list with missing photos: the first six of "
                                                                  "each set must be there to repeat the figure."]))


if __name__ == "__main__":
    main()
