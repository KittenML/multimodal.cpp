#!/usr/bin/env python3
"""Writes ui/licences.html: the licences of the libraries in the app, which Help > Licences shows. Run it before a build."""
import html, json, pathlib, re, subprocess

HERE = pathlib.Path(__file__).resolve().parent
NAMES = re.compile(r"(licen[cs]e|copying|copyright|notice|unlicense)", re.I)


def output(*command):
    return subprocess.run(command, cwd=HERE / "src-tauri", check=True, stdout=subprocess.PIPE, encoding="utf-8").stdout


system = re.search(r"^host: (.+)$", output("rustc", "-vV"), re.M)[1]
graph = json.loads(output("cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", system))
packages = {package["id"]: package for package in graph["packages"]}
uses = {node["id"]: [one["pkg"] for one in node["deps"] if any(kind["kind"] is None for kind in one["dep_kinds"])]
        for node in graph["resolve"]["nodes"]}
app = graph["resolve"]["root"]
found, new = set(), [app]
while new:  # all that the app uses, but not what only builds or tests it
    one = new.pop()
    if one not in found:
        found.add(one)
        new += uses[one]
rows, texts = [], {}
for package in sorted((packages[one] for one in found - {app}), key=lambda one: (one["name"], one["version"])):
    name = f'{package["name"]} {package["version"]}'
    licence = package["license"] or "see its text below"
    if not package["license"] and not package["license_file"]:
        raise SystemExit(f"{name} names no licence")
    rows.append(f"<li>{html.escape(name)}: {html.escape(licence)}</li>")
    folder = pathlib.Path(package["manifest_path"]).parent
    files = {file for file in folder.iterdir() if file.is_file() and NAMES.match(file.name)}
    if package["license_file"]:
        files.add(folder / package["license_file"])
    for file in sorted(files):
        texts.setdefault(file.read_text("utf-8", "replace").strip(), []).append(name)
bodies = "\n".join(f"<h2>{html.escape(', '.join(dict.fromkeys(names)))}</h2>\n<pre>{html.escape(text)}</pre>" for text, names in texts.items())
(HERE / "ui" / "licences.html").write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Licences</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<main class="report licences">
<h1>Licences</h1>
<p>This app is part of Multimodal.cpp, under the Apache License 2.0. It contains these libraries. The source of each is on crates.io, under its name.</p>
<ul>
{chr(10).join(rows)}
</ul>
{bodies}
</main>
</body>
</html>
""", "utf-8")
print(f"{len(rows)} libraries, {len(texts)} licence texts")
