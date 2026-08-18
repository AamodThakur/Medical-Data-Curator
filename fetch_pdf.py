"""Download a PDF from a URL, or find the PDF link on an article page.

Publisher sites reject the default python-requests User-Agent and some serve a
challenge page with HTTP 200, so a "successful" download can easily be HTML.
Everything here therefore checks the %PDF magic bytes rather than the status code
or the Content-Type header.

    python fetch_pdf.py <url> [--dest pdfs]

If the URL is an HTML page, its <meta name="citation_pdf_url"> / <a href="*.pdf">
links are tried in order.
"""

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import urljoin, urlparse

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")


def _get(url, referer=None, timeout=90):
    import requests  # noqa: PLC0415
    headers = {"User-Agent": UA, "Accept": "*/*"}
    if referer:
        headers["Referer"] = referer
    r = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
    r.raise_for_status()
    return r


def _name_for(url, resp, fallback="download.pdf"):
    cd = resp.headers.get("content-disposition", "")
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', cd)
    name = m.group(1) if m else Path(urlparse(url).path).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or fallback
    return name if name.lower().endswith(".pdf") else name + ".pdf"


def _pdf_links(html, base):
    """Candidate PDF URLs from an article page, best guess first."""
    out = []
    m = re.search(r'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)',
                  html, re.I)
    if m:
        out.append(m.group(1))
    out += re.findall(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', html, re.I)
    seen, uniq = set(), []
    for u in out:
        u = urljoin(base, u)
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq


def download(url, dest_dir="pdfs", referer=None):
    """Fetch `url` (a PDF or an article page) and return the local PDF path."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    resp = _get(url, referer or f"{urlparse(url).scheme}://{urlparse(url).netloc}/")

    if resp.content[:5] != b"%PDF-":
        html = resp.text
        links = _pdf_links(html, url)
        if not links:
            raise SystemExit(f"no PDF at {url} and no PDF link on the page "
                             f"(got {len(resp.content)} bytes of {resp.headers.get('content-type')})")
        for link in links:
            try:
                sub = _get(link, referer=url)
            except Exception as exc:                          # noqa: BLE001
                print(f"  {link} -> {type(exc).__name__}")
                continue
            if sub.content[:5] == b"%PDF-":
                resp, url = sub, link
                break
            print(f"  {link} -> not a PDF ({sub.headers.get('content-type')})")
        else:
            raise SystemExit(f"none of {len(links)} candidate links returned a PDF")

    path = dest_dir / _name_for(url, resp)
    path.write_bytes(resp.content)
    print(f"{url}\n  -> {path} ({len(resp.content) / 1e6:.2f} MB)")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="+")
    ap.add_argument("--dest", default="pdfs")
    args = ap.parse_args(argv)
    for u in args.url:
        download(u, args.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
