"""Readers for the less common Test file types: SQLite, ZIP, HTML, XML, LAZ, GeoTIFF (synthetic files only)."""
import json
import sqlite3
import zipfile

import numpy as np
import pandas as pd
import pytest

from zindi_qa import agent, tools
from zindi_qa.data_io import Question


def _register(tmp_path, files: dict[str, str]):
    tools.register({f"SRC_{i}": (tmp_path / stored, name) for i, (stored, name) in enumerate(files.items())})


def test_sqlite_zip_html_xml(tmp_path):
    con = sqlite3.connect(tmp_path / "g.sqlite")
    con.execute("CREATE TABLE nodes (id INTEGER, labels_json TEXT, properties_json TEXT)")
    con.executemany("INSERT INTO nodes VALUES (?, ?, ?)", [
        (1, '["Building"]', '{"height": 12.5, "use": "school"}'),
        (2, '["Building", "Heritage"]', '{"height": 7.0, "use": "church"}'),
        (3, '["Tree"]', '{"species": "Tilia"}')])
    con.commit()
    con.close()
    with zipfile.ZipFile(tmp_path / "feed.zip", "w") as z:
        z.writestr("gtfs/stops.txt", "stop_id,stop_name\nS1,Main St\nS2,Park\n")
    (tmp_path / "p.html").write_text("<html><script>var x = 1;</script><h1>Title</h1><table><tr><td>a</td><td>b</td></tr></table></html>")
    (tmp_path / "w.xml").write_text('<?xml version="1.0"?><wfs:FeatureCollection xmlns:wfs="x" numberOfFeatures="300"/>')
    _register(tmp_path, {"g.sqlite": "g.sqlite", "feed.zip": "feed.zip", "p.html": "p.html", "w.xml": "w.xml"})

    assert tools.sqlite_tables("g.sqlite") == ["nodes"]
    n = tools.table("g.sqlite", "nodes")
    assert n["labels_json"].iloc[1] == ["Building", "Heritage"]
    wide = tools.flatten(n[n["labels_json"].apply(lambda l: "Building" in l)], "properties_json")
    assert list(wide["height"]) == [12.5, 7.0]
    assert int(tools.sql("g.sqlite", "SELECT count(*) AS n FROM nodes, json_each(labels_json) j WHERE j.value='Building'").n[0]) == 2
    assert "Building=2" in agent.sqlite_card("g.sqlite")

    assert [n for n, _ in tools.zip_members("feed.zip")] == ["gtfs/stops.txt"]
    assert list(tools.table("feed.zip/stops.txt").stop_name) == ["Main St", "Park"]
    assert "2 rows" in agent.zip_card("feed.zip")

    html = tools.text("p.html")
    assert html.startswith("Title") and "var x" not in html and "a | b" in html
    assert "numberOfFeatures=300" in tools.text("w.xml")


def _square(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def test_points_inside_polygon_with_hole(tmp_path):
    laspy = pytest.importorskip("laspy")
    las = laspy.create(point_format=6, file_version="1.4")
    las.header.scales = [0.01, 0.01, 0.01]
    xs = np.array([0.0, 10.0, 5.0, 5.0, 20.0])  # boundary, boundary, inside the hole, inside, outside
    ys = np.array([0.0, 5.0, 5.0, 8.0, 20.0])
    las.x, las.y, las.z = xs, ys, np.arange(5.0)
    las.classification = np.array([2, 2, 9, 9, 1], dtype=np.uint8)
    las.return_number = np.array([1, 1, 1, 2, 1], dtype=np.uint8)
    las.number_of_returns = np.array([1, 1, 2, 2, 1], dtype=np.uint8)
    las.write(tmp_path / "s.las")
    (tmp_path / "a.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"name": "A"},
        "geometry": {"type": "Polygon", "coordinates": [_square(0, 0, 10, 10), _square(4, 4, 6, 6)]}}]}))
    _register(tmp_path, {"s.las": "s.las", "a.geojson": "a.geojson"})

    h = tools.las_header("s.las")
    assert h["point_count"] == 5 and h["crs"] is None
    p = tools.points("s.las")
    assert list(p.columns[:4]) == ["x", "y", "z", "classification"] and p.withheld.dtype == bool
    a = tools.geo("a.geojson")
    m = tools.inside(a[a["name"] == "A"], p.x, p.y)
    assert m.tolist() == [True, True, False, True, False]
    with pytest.raises(ValueError, match="empty"):
        tools.inside(a[a["name"] == "B"], p.x, p.y)
    card = agent.laz_card("s.las")
    assert "2=2" in card and "9=2" in card and "NONE" in card


def test_raster_mask_and_cell_areas(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    dsm = np.array([[10, 12, 9], [20, -9999, 8], [5, 6, 7]], dtype="float32")
    for name, arr in (("dsm.tif", dsm), ("dtm.tif", np.full((3, 3), 4, dtype="float32"))):
        with rasterio.open(tmp_path / name, "w", driver="GTiff", width=3, height=3, count=1, dtype="float32",
                           crs="EPSG:27700", transform=from_origin(0, 3, 1, 1), nodata=-9999) as r:
            r.write(arr, 1)
    cls = np.array([[10, 10, 0], [80, 10, 30]], dtype="uint8")
    with rasterio.open(tmp_path / "lc.tif", "w", driver="GTiff", width=3, height=2, count=1, dtype="uint8",
                       crs="EPSG:4326", transform=from_origin(18.0, -33.0, 0.001, 0.001), nodata=0) as r:
        r.write(cls, 1)
    (tmp_path / "b.geojson").write_text(json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {
        "name": "urn:ogc:def:crs:EPSG::27700"}}, "features": [{"type": "Feature", "properties": {"name": "B"},
        "geometry": {"type": "Polygon", "coordinates": [_square(0, 1, 2, 3)]}}]}))
    _register(tmp_path, {"dsm.tif": "dsm.tif", "dtm.tif": "dtm.tif", "lc.tif": "lc.tif", "b.geojson": "b.geojson"})

    d = tools.raster("dsm.tif") - tools.raster("dtm.tif")
    assert np.isnan(d[1, 1]) and d[0, 1] == 8
    m = tools.raster_mask("dsm.tif", tools.geo("b.geojson"))
    assert m.tolist() == [[True, True, False], [True, True, False], [False, False, False]]
    area = tools.cell_areas("dsm.tif")
    sel = m & np.isfinite(d)
    assert int(sel.sum()) == 3 and area[sel].sum() == pytest.approx(3.0)
    assert tools.raster_info("dsm.tif")["nodata"] == -9999

    c = tools.raster("lc.tif")
    assert c.dtype == np.uint8 and int((c == 0).sum()) == 1
    a = tools.cell_areas("lc.tif")
    assert a.shape == (2, 3) and 9000 < a[0, 0] < 11000  # ~ 92 m x 111 m at 33 deg S
    assert "10=3" in agent.raster_card("lc.tif") and "valid cells 8" in agent.raster_card("dsm.tif")


def test_code_prompt_only_documents_present_types(tmp_path):
    con = sqlite3.connect(tmp_path / "graph.sqlite")
    con.execute("CREATE TABLE nodes (id INTEGER)")
    con.commit()
    con.close()
    (tmp_path / "stops.txt").write_text("stop_id,stop_name\nS1,Main St\n")
    (tmp_path / "levels.txt").write_text("level_id,level_index\nL1,0\n")
    sources = {"SRC_0": (tmp_path / "graph.sqlite", "graph.sqlite"), "SRC_1": (tmp_path / "stops.txt", "stops.txt"),
               "SRC_2": (tmp_path / "levels.txt", "levels.txt")}
    tools.register(sources)
    q = Question(id="x", question="What level index does each level have?")
    p = agent.code_system(q, sources)
    assert "raster_mask" not in p and "points(" not in p and "cell(" not in p  # no LAZ, raster or workbook help
    assert "'graph.sqlite'" in p and "table('levels.txt')" in p  # real names; the file the question names first
    assert "nodes" in p


def test_errors_point_to_the_right_tool(tmp_path):
    con = sqlite3.connect(tmp_path / "graph.sqlite")
    con.execute("CREATE TABLE nodes (id INTEGER)")
    con.execute("INSERT INTO nodes VALUES (1)")
    con.commit()
    con.close()
    (tmp_path / "stops.txt").write_text("stop_id,stop_name\nS1,Main St\n")
    (tmp_path / "Attribution.txt").write_text("Data by the city. Licence CC BY 4.0, see the portal.\nMore text, here.\n")
    (tmp_path / "data.csv").write_text("a,b\n1,2\n")
    _register(tmp_path, {"graph.sqlite": "graph.sqlite", "stops.txt": "stops.txt", "Attribution.txt": "Attribution.txt",
                         "data.csv": "data.csv"})

    with pytest.raises(TypeError, match=r"not a spreadsheet.*table\('data.csv'\)"):
        tools.cell("data.csv", "A1")  # two arguments: the type error must still come first
    with pytest.raises(TypeError, match="not a spreadsheet"):
        tools.sheet("stops.txt")
    assert tools.table("nodes").shape == (1, 1)  # a SQLite table name, not a file
    assert tools.resolve("/kaggle/input/x/stops.txt").name == "stops.txt"
    assert tools.resolve("bus_data.csv").name == "data.csv"  # the only .csv file
    with pytest.raises(FileNotFoundError, match="did you mean 'stops.txt'"):
        tools.resolve("stopz.txt")

    assert agent._csv_like(tmp_path / "stops.txt") and not agent._csv_like(tmp_path / "Attribution.txt")
    sources = dict(tools._SOURCES)
    assert set(agent.file_kinds(sources)) == {"db", "csv", "doc"}
    msg = agent.retry_message(sources, "", "KeyError: x")
    assert "table(file, 'tablename') for 'graph.sqlite'" in msg and "text(file) for 'Attribution.txt'" in msg

    code = "import geo\nfrom zindi_qa.tools import table\n    from tools import cell\nimport geopandas as gpd\nimport math"
    kept = agent.strip_helper_imports(code).splitlines()
    assert kept[0].startswith("pass") and kept[2].startswith("    pass") and kept[3:] == ["import geopandas as gpd", "import math"]


def test_zip_source_unpacked_into_a_folder(tmp_path):
    """Kaggle unpacks .zip files inside an uploaded dataset; the helpers must read the folder the same way."""
    d = tmp_path / "SRC_9__feed"
    (d / "gtfs").mkdir(parents=True)
    (d / "gtfs" / "stops.txt").write_text("stop_id,stop_name\nS1,Main St\n")
    tools.register({"SRC_9": (d, "feed.zip")})
    assert [n for n, _ in tools.zip_members("feed.zip")] == ["gtfs/stops.txt"]
    assert list(tools.table("feed.zip/stops.txt").stop_name) == ["Main St"]
    assert "1 rows" in agent.zip_card("SRC_9")


def test_table_numbers_separators_and_keys(tmp_path):
    """table() gives numbers for numeric columns (pandas' default), keeps keys/zero-padded codes as text, and reads
    semicolon files with decimal commas; a BOM and padded header names are cleaned."""
    (tmp_path / "a.csv").write_text("\ufeffstop_id,cnt,temp,code_postal,note\n12,5,0.5,01000,x\n13,,1.25,75001,NA\n14,7,NA,13001,\n",
                                    encoding="utf-8")
    (tmp_path / "b.csv").write_text("\ufeff\ufefftimestamp;MT_162 ;UIC\n2011-01-01 00:15:00;158,25;0087313759\n"
                                    "2011-01-01 00:30:00;181,5;0087313760\n", encoding="utf-8")
    (tmp_path / "c.json").write_text(json.dumps([{"_id": 1, "h": "12.5", "kind": "oak"}, {"_id": 2, "h": "", "kind": 3}]),
                                     encoding="utf-8")
    _register(tmp_path, {"a.csv": "a.csv", "b.csv": "b.csv", "c.json": "c.json"})
    a = tools.table("a.csv")
    assert a["cnt"].sum() == 12 and a["cnt"].isna().sum() == 1
    assert a["temp"].dtype == "float64" and a["temp"].sum() == 1.75
    assert a["stop_id"].tolist() == ["12", "13", "14"]  # key column stays text, so joins with other files still match
    assert a["code_postal"].tolist() == ["01000", "75001", "13001"]  # leading zero: a code, not a number
    assert not pd.api.types.is_numeric_dtype(a["note"])
    b = tools.table("b.csv")
    assert list(b.columns) == ["timestamp", "MT_162", "UIC"]
    assert b["MT_162"].tolist() == [158.25, 181.5]
    assert b["UIC"].tolist() == ["0087313759", "0087313760"]
    c = tools.table("c.json")
    assert c["h"].tolist()[0] == 12.5 and pd.isna(c["h"].tolist()[1])
    assert not pd.api.types.is_numeric_dtype(c["kind"])  # mixed text and numbers stay as they are
