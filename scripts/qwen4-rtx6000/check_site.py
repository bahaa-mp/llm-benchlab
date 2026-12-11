"""Check the two static report pages, their downloads and their social previews."""

import os
import struct
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit


class ReportPage(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = []
        self.canonical = ""
        self.metadata = {}
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "link" and attrs.get("rel") == "canonical":
            self.canonical = attrs.get("href", "")
        if tag == "meta" and "property" in attrs:
            self.metadata[attrs["property"]] = attrs.get("content", "")
        self.links.extend(attrs[key] for key in ("href", "src") if key in attrs)
        for candidate in attrs.get("srcset", "").split(","):
            if candidate.strip():
                self.links.append(candidate.split()[0])


def check_site(folder):
    pages = {
        name: ReportPage(folder / name) for name in ("index.html", "capacity.html")
    }
    base = os.environ.get("BENCHLAB_SITE_URL") or pages["index.html"].canonical
    base = base.rstrip("/") + "/"
    site = urlsplit(base)
    if site.scheme not in ("https", "http") or not site.netloc:
        raise ValueError(f"Missing absolute site URL: {base}")
    for name, page in pages.items():
        address = base if name == "index.html" else urljoin(base, name)
        if page.canonical != address or page.metadata.get("og:url") != address:
            raise ValueError(f"{name}: canonical and og:url must match {address}")
        for key in ("og:title", "og:description", "og:image", "og:image:alt"):
            if not page.metadata.get(key, "").strip():
                raise ValueError(f"{name}: missing {key}")
        image = page.metadata["og:image"]
        if not image.startswith(base):
            raise ValueError(f"{name}: preview image must use the absolute site URL")
        for ref in [*page.links, image]:
            target = urlsplit(urljoin(address, ref))
            if (target.scheme, target.netloc) != (site.scheme, site.netloc):
                continue  # External source citations do not depend on the built folder.
            if not target.path.startswith(site.path):
                raise ValueError(f"{name}: link falls outside the deployed site: {ref}")
            relative = unquote(target.path[len(site.path) :]) or "index.html"
            file = (folder / relative).resolve()
            if not file.is_relative_to(folder) or not file.is_file():
                raise ValueError(f"{name}: missing local link target: {ref}")
            if (
                target.fragment
                and relative in pages
                and unquote(target.fragment) not in pages[relative].ids
            ):
                raise ValueError(f"{name}: missing local heading: {ref}")
            if ref == image:
                with file.open("rb") as source:
                    header = source.read(24)
                if header[:8] != b"\x89PNG\r\n\x1a\n":
                    raise ValueError(f"{name}: preview image must be a PNG")
                width, height = struct.unpack(">II", header[16:24])
                if width < 1200 or height < 627:
                    raise ValueError(
                        f"{name}: preview image too small: {width}x{height}"
                    )
                if (str(width), str(height)) != (
                    page.metadata.get("og:image:width"),
                    page.metadata.get("og:image:height"),
                ):
                    raise ValueError(
                        f"{name}: preview image dimensions differ from the metadata"
                    )
    print(f"Checked both articles, local links, anchors and preview images for {base}")


if __name__ == "__main__":
    check_site(Path("dist/rebuilt-qwen4").resolve())
