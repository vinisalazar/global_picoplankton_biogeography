#!/usr/bin/env python
"""Size fraction (prefilter and collection filter) for the 1,454 analysed samples.

Two steps:

  build_size_fraction.py fetch   # cache NCBI BioSample and SRA XML (E-utilities)
  build_size_fraction.py build   # write revision/data/size_fraction.tsv

Per-project evidence comes from the source papers (curated in PROJECTS below,
quotes checked against the full text) and, where a project mixes fractions
(Tara), from the per-sample BioSample attributes. The cache lives outside the
project tree, in CACHE.
"""
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

ROOT = Path("/data/gpfs/projects/punim1989/mhrz_revision")
DEPTH = ROOT / "revision/data/sample_depth.tsv"
OUT = ROOT / "revision/data/size_fraction.tsv"
CACHE = Path("/data/scratch/projects/punim1293/vini/mhrz_revision/size_fraction_cache")
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def samples():
    d = pd.read_csv(DEPTH, sep="\t")
    return d[d["Included in final analysis"] == True].copy()  # noqa: E712


# ---------------------------------------------------------------- fetch


def _post(endpoint, data, tries=4):
    for i in range(tries):
        r = requests.post(f"{EUTILS}/{endpoint}", data=data, timeout=120)
        if r.ok:
            return r.text
        time.sleep(2 + 3 * i)
    r.raise_for_status()


def fetch_biosamples(accs, out):
    """esearch the accessions (efetch does not take them directly), then efetch."""
    accs = sorted(set(accs))
    chunks = []
    for i in range(0, len(accs), 200):
        batch = accs[i : i + 200]
        term = " OR ".join(f"{a}[accn]" for a in batch)
        res = ET.fromstring(_post("esearch.fcgi", {"db": "biosample", "term": term, "retmax": 1000}))
        uids = [e.text for e in res.iter("Id")]
        xml = _post("efetch.fcgi", {"db": "biosample", "id": ",".join(uids), "retmode": "xml"})
        chunks.append(xml)
        time.sleep(0.5)
    out.write_text("\n".join(chunks))


def fetch_sra(runs, out):
    runs = sorted(set(runs))
    chunks = []
    for i in range(0, len(runs), 150):
        xml = _post("efetch.fcgi", {"db": "sra", "id": ",".join(runs[i : i + 150]), "rettype": "full", "retmode": "xml"})
        chunks.append(xml)
        time.sleep(0.5)
    out.write_text("\n".join(chunks))


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    s = samples()
    bs = [a for x in s["BioSample"].dropna() for a in str(x).split(",")]
    runs = sorted({r for x in s["Runs analysed"].dropna() for r in str(x).split(",")} | set(s["SRA run"].dropna()))
    fetch_biosamples(bs, CACHE / "biosample.xml")
    fetch_sra(runs, CACHE / "sra.xml")


# ---------------------------------------------------------------- parse


def _split_xml(text, tag):
    """The cache holds several concatenated XML documents; yield the elements."""
    for doc in text.split("<?xml")[1:]:
        doc = "<?xml" + doc
        root = ET.fromstring(doc.encode())
        yield from root.iter(tag)


def biosample_attributes():
    rows = {}
    files = [CACHE / "biosample.xml", CACHE / "biosample_excluded.xml"]  # second: File S1 rows not analysed
    text = "\n".join(f.read_text() for f in files if f.exists())
    for bs in _split_xml(text, "BioSample"):
        acc = bs.get("accession")
        attrs = {a.get("attribute_name"): (a.text or "").strip() for a in bs.iter("Attribute")}
        for i in bs.iter("Id"):
            if i.get("db") == "SRA":
                attrs["_sra_sample"] = i.text
        title = bs.find("Description/Title")
        attrs["_title"] = title.text if title is not None else ""
        rows[acc] = attrs
    return rows


def sra_experiments():
    rows = {}
    text = (CACHE / "sra.xml").read_text()
    for pkg in _split_xml(text, "EXPERIMENT_PACKAGE"):
        exp = pkg.find("EXPERIMENT")
        des = exp.find("DESIGN")
        info = {
            "experiment": exp.get("accession"),
            "exp_title": (exp.findtext("TITLE") or "").strip(),
            "design": (des.findtext("DESIGN_DESCRIPTION") or "").strip(),
            "protocol": (des.findtext("LIBRARY_DESCRIPTOR/LIBRARY_CONSTRUCTION_PROTOCOL") or "").strip(),
            "lib_name": (des.findtext("LIBRARY_DESCRIPTOR/LIBRARY_NAME") or "").strip(),
            "sample_acc": pkg.find("SAMPLE").get("accession") if pkg.find("SAMPLE") is not None else "",
        }
        sattrs = {}
        for a in pkg.iter("SAMPLE_ATTRIBUTE"):
            sattrs[(a.findtext("TAG") or "").strip()] = (a.findtext("VALUE") or "").strip()
        info["sample_attrs"] = sattrs
        for run in pkg.iter("RUN"):
            r = dict(info)
            r["run_alias"] = run.get("alias")
            rows[run.get("accession")] = r
    return rows


# ---------------------------------------------------------------- evidence
# Quotes are verbatim from the full text (PMC) or the deposited metadata.
# prefilter_um lists every prefilter in order ("none" or "not reported" if
# absent); filter_um is the collection filter; size_range_um is the retained
# fraction. Whole water = no prefilter below 20 µm.

DOI = {
    "larkin2021": "doi:10.1038/s41597-021-00889-9",
    "biller2018": "doi:10.1038/sdata.2018.176",
    "nowinski2019": "doi:10.1038/s41597-019-0132-4",
    "hugerth2015": "doi:10.1186/s13059-015-0834-7",
    "alneberg2018": "doi:10.1038/sdata.2018.146",
    "aylward2017": "doi:10.1073/pnas.1714821114",
    "debroas2022": "doi:10.1038/s43705-022-00167-8",
    "galand2018": "doi:10.1038/s41396-018-0158-1",
    "kruger2019": "doi:10.1038/s41396-019-0476-y",
    "teeling2016": "doi:10.7554/eLife.11888",
    "cao2020": "doi:10.1186/s40168-020-00826-9",
    "haroon2016": "doi:10.1038/sdata.2016.50",
    "sieradzki2018": "doi:10.7717/peerj.5798",
    "sieradzki2019": "doi:10.1038/s41467-019-09106-z",
    "lopezperez2017": "doi:10.1371/journal.pgen.1007018",
    "haromoreno2018": "doi:10.1186/s40168-018-0513-5",
    "haromoreno2019": "doi:10.3389/fmicb.2019.02926",
    "li2018": "doi:10.3389/fmicb.2018.00623",
    "saw2020": "doi:10.1128/mBio.02975-19",
    "colatriano2018": "doi:10.1038/s42003-018-0086-7",
    "pesant2015": "doi:10.1038/sdata.2015.23",
}

WW, FR, UN = "whole water", "fractionated", "unknown"

BGS_VOL = {"I07N": "4 L or 2-4 L", "I09N": "10 L", "C13.5/A13.5": "5-10 L", "P18": "2 L",
           "AMT28": "2 L", "NH1418": "2 L", "AE1319": "2 L", "BVAL46": "2 L"}

# Division -> (category, prefilter_um, filter_um, size_range_um, evidence, source)
PROJECTS = {
    "GEOTRACES": (WW, "none", "0.2", ">0.2",
        'Biller et al. 2018: "Whole water samples were collected onto 0.2 μm filters"; "passing 100 mL of seawater '
        'through a 25mm diameter, 0.2 μm pore size polycarbonate filter under vacuum". Volume 100 mL.',
        DOI["biller2018"]),
    "Monterey bloom": (FR, "5", "0.22", "0.22-5",
        'Nowinski et al. 2019: the ESP "filtered up to 1 L of seawater sequentially through a 5.0 µm pore-size '
        'polyvinylidene fluoride filter ... stacked on top of a 0.22 µm pore-size polyvinylidene fluoride filter"; '
        'nucleic acids "were obtained from the same 0.22 µm filter (0.22–5.0 μm size fraction)"; Niskin grab samples '
        'used the same filters. Volume up to 1 L. The paper lists 84 metagenomes (all 84 here).',
        DOI["nowinski2019"]),
    "Hawaii bloom": (WW, "none reported", "0.2", ">0.2",
        'Aylward et al. 2017: "Samples were collected from a total of 44 time-points, and metagenomes were sequenced '
        'from the >0.2 μm and the 0.2 > 0.03 μm size fractions (the cellular and viral size fractions, respectively)". '
        'BioSample samp_collect_device = "0.20 µm filter"; SRA design "TruSeq LT", the cellular-fraction library kit. '
        'Filter type and volume not given in the main text (cruise methods cited to Wilson et al. 2017, not read).',
        DOI["aylward2017"]),
    "Med. coastal": (FR, "3", "0.22", "0.22-3",
        'Debroas et al. 2022 (same 40 SOLA samples, PRJEB26919): "A volume of 5 L was prefiltered through 3-μm '
        'pore-size polycarbonate filters ... and the microbial biomass was collected on 0.22-μm pore-size GV Sterivex '
        'cartridges". BioProject PRJEB26919: "Samples were prefiltered on 3 μm filters and collected on 0.22 μm '
        'filters." Volume 5 L. Original sampling paper Galand et al. 2018 (full text not read).',
        f'{DOI["debroas2022"]}; BioProject PRJEB26919; {DOI["galand2018"]}'),
    "North Sea": (FR, "10 > 3", "0.2", "0.2-3",
        'Krüger et al. 2019: "Free-living bacteria were separated from particle-attached bacteria by prefiltration '
        'through 10 and 3 µm pore-size filters and collected on 0.2 µm pore-size filters"; "Thirty-eight surface '
        'seawater metagenome samples were sequenced at ... DOE-JGI" (all 38 here). Teeling et al. 2016: biomass '
        '"harvested on 0.2 µm pore sized filters after pre-filtration with 10 µm and 3 µm pore sized filters".',
        f'{DOI["kruger2019"]}; {DOI["teeling2016"]}'),
    "NS polar": (WW, "not reported", "0.22", ">0.22",
        'Cao et al. 2020: "Seawater samples were collected and filtered through 0.22-μm polycarbonate membrane filters '
        '(Millipore, MA, USA)." No prefilter or volume reported. BioSample has no filter attribute.',
        DOI["cao2020"]),
    "Red Sea": (FR, "1.2 (inferred from the stated fraction)", "0.1", "0.1-1.2",
        'Haroon et al. 2016: "A total of 45 samples of 20 l each were collected and filtered through a series of '
        'filters"; "Genomic DNA was extracted from the 0.1–1.2 μm size fraction". Volume 20 L. Filter types not given.',
        DOI["haroon2016"]),
    "San Pedro Channel": (FR, "80 mesh > 1 (glass fibre)", "0.22", "0.22-1",
        'Sieradzki et al. 2018 (metagenomes ERS1869885–ERS1869896): "Ten liters of surface seawater ... seawater was '
        'prefiltered through a 1 µm glass fiber syringe filter (Pall, Acrodisc 25 mm) followed by a 0.22 µm Sterivex '
        'polyethersulfone filter". Sieradzki et al. 2019 (same 2012-13 samples): "Duplicate samples of 20 l were '
        'filtered in each location through an 80 µm mesh followed by a glass fiber syringe prefilter ... and a 0.2 µm '
        'PES Sterivex filter". Volume 10 L (2018) or 20 L (2019).',
        f'{DOI["sieradzki2018"]}; {DOI["sieradzki2019"]}'),
    "Canada Basin": (FR, "50 mesh > 3", "0.22", "0.22-3",
        'Colatriano et al. 2018: "Twelve samples for metagenomics were collected in September 2015 during the Joint '
        'Ocean Ice Study cruise to the Canada Basin. For each sample, 4–8 L of seawater was sequentially filtered '
        'through a 50 μm pore mesh, followed by a 3 μm pore size polycarbonate filter and a 0.22 μm pore size Sterivex '
        'filter". Volume 4-8 L. Link to these BioSamples inferred: the paper cites JGI GOLD Ga0133547, and the JGI '
        '"ArcticOcean_MG_CB*" BioProjects PRJNA367427-PRJNA367438 are twelve, matching.',
        DOI["colatriano2018"]),
}


def _attr(d, *keys):
    for k in keys:
        if d.get(k):
            return d[k]
    return ""


def classify(r, bs, sra):
    div, acc = r["Division"], r["BioSample"].split(",")[0]
    b = bs[acc]
    runs = r["Runs analysed"].split(",")

    if r["BioProject"] == "PRJNA656268":  # Bio-GO-SHIP
        return (WW, "none", "0.22", ">0.22",
                'Larkin et al. 2021: "On all cruises, whole (i.e., no size fractionation) surface water was collected"; '
                '"gently filtered through a 0.22 μm pore size Sterivex filter". '
                f'Volume for {div}: {BGS_VOL[div]} (Table 1).', DOI["larkin2021"])

    if div.startswith("Tara"):
        sa = sra[runs[0]]["sample_attrs"]  # sample the analysed runs belong to
        lo = _attr(sa, "size fraction lower threshold", "Size Fraction Lower Threshold")
        up = _attr(sa, "size fraction upper threshold", "Size Fraction Upper Threshold")
        lab = _attr(sa, "protocol label", "Protocol Label")
        ers = sra[runs[0]]["sample_acc"]
        sacc = next((k for k, v in bs.items() if v.get("_sra_sample") == ers), ers)
        sacc = f"{sacc} ({ers})" if sacc != ers else ers
        note = ""
        if r["Sample name"] == "ERS492821":
            note = " Analysed runs belong to sister filter ERS492814 (see run audit); thresholds are those of ERS492814."
        return (FR, f"200 mesh > 20 mesh > {up}", lo, f"{lo}-{up}",
                f'BioSample {sacc}: size fraction lower threshold {lo} µm, upper threshold {up} µm; protocol label '
                f'"{lab}". Pesant et al. 2015: seawater "pre-filtered successively on nylon conical sieves with a mesh '
                f'of 200 μm and 20 μm" before on-board membrane fractionation.{note}',
                f'BioSample {sacc}; {DOI["pesant2015"]}')

    if r["BioProject"] == "PRJNA273799":  # Baltic LMO 2012
        return (FR, "3", "0.22", "0.22-3",
                'Hugerth et al. 2015: "Samples were filtered successively at 3.0 μm and 0.22 μm. The 0.22 μm fraction '
                'was used for DNA extraction." BioSample filter_fraction (um) = "0.22 – 3", samp_size (L) = 10; SRA '
                'design "surface water filter fraction from 0.2-3 um". Alneberg et al. 2018: "LMO 2012 (N=37, '
                '0.2–3.0 μm)". Volume 10 L.',
                f'{DOI["hugerth2015"]}; {DOI["alneberg2018"]}')

    if r["BioProject"] == "PRJEB22997":  # Baltic transect / redoxcline 2014
        smp = b.get("sample material processing", "")
        if ">0.2" in smp:
            return (WW, "none", "0.2", ">0.2",
                    f'BioSample {acc} ({b["_title"]}): "{smp}". Alneberg et al. 2018 (Baltic Transect 2014, N=30, '
                    '>0.2 μm): "For DNA analysis, 1 L of seawater was directly filtered onto a 47 mm Durapore membrane '
                    'filter with 0.2 μm pore size". Volume 1 L.', f'{DOI["alneberg2018"]}; BioSample {acc}')
        return (FR, "3", "0.2", "0.2-3",
                f'BioSample {acc} ({b["_title"]}, Boknis Eck redoxcline): "{smp}". Alneberg et al. 2018: water "from '
                'the mixed oxygenated layer ... was captured on a 3 μm pore size membrane filters (Whatman, Maidstone, '
                'UK) followed by 0.2 μm pore size Sterivex-GV filters".', f'{DOI["alneberg2018"]}; BioSample {acc}')

    if div == "Mediterranean":
        title = b["_title"]
        if "15m-7h" in title or "15m-14h" in title:
            return (FR, "20 > 5", "0.22", "0.22-5",
                    f'{title}: bottle-confinement sample, not filtered directly from the water column. Haro-Moreno et '
                    'al. 2019: samples "were collected and stored in 30 L opaque bottles at air temperature (ca. 25°C) '
                    '... Three samples were filtered at 7 h post-incubation and two after 14 h. Independently of the time '
                    'of the incubation, all seawater samples were sequentially filtered on board through 20, 5, and 0.22 '
                    'μm pore size polycarbonate filters"; "DNA was extracted from the 0.22 μm filter".',
                    DOI["haromoreno2019"])
        if r["BioProject"] == "PRJNA352798":
            return (FR, "20 > 5", "0.22", "0.22-5",
                    f'{title}: Haro-Moreno et al. 2018: "These seawater samples (200 L each)"; "All seawater samples '
                    'were sequentially filtered on board through 20, 5, and 0.22 μm pore size polycarbonate filters"; '
                    '"DNA extraction was performed from the 0.22 μm filter". SRA design: "DNA was extracted from the '
                    '0.22 micron filter (small, planktonic fraction)". Volume 200 L.', DOI["haromoreno2018"])
        design = sra[runs[0]]["design"]
        extra = ' SRA design: "obtained from the 5-0.22 microns fraction".' if "5-0.22" in design else ""
        return (FR, "20 mesh > 5", "0.22", "0.22-5",
                f'{title} (not a "-LF" large-fraction sample): López-Pérez et al. 2017: "All seawater samples were '
                'sequentially filtered on board through 20 μm nylon mesh and 5 and 0.22 μm pore size polycarbonate '
                'filters"; non-LF metagenomes are the "free-living prokaryotic communities (0.22–5.0 μm)".' + extra,
                DOI["lopezperez2017"])

    if r["BioProject"] == "PRJNA398459":  # western subarctic Pacific
        return (FR, "3", "0.22", "0.22-3",
                'Li et al. 2018: "Approximately 40 l of seawater were collected from the surface of Stn. WSP1, WSP2, '
                'WSP3, and WSP5"; water "was then pre-filtered through 3.0 μm filters, and then filtered onto 0.22 μm '
                'pore-size polycarbonate membranes". Volume 40 L.', DOI["li2018"])

    if r["BioProject"] == "PRJDB5777":  # JAMSTEC trench project
        sub = b.get("sample_name", "")
        if sub.startswith(("KR1111", "KR1401")):
            return (WW, "none reported", "0.22", ">0.22",
                    f'{b["_title"]} ({sub}): Saw et al. 2020 (Izu-Ogasawara KR11-11, Mariana KR14-01; metagenomes '
                    'DRA005790 and DRA005792): "microbial cells in approximately 3 to 4 liters of seawater were filtered '
                    'using a cellulose acetate membrane filter (pore size, 0.22 μm; diameter, 47 mm; Advantec)". '
                    'Volume 3-4 L.', f'{DOI["saw2020"]}; BioSample {acc}')
        return (UN, "unknown", "unknown", "unknown",
                f'{b["_title"]} ({sub}, DRA005793): no publication describing the Kuril Trench metagenomes found; '
                'metadata give no filter. Probably the same protocol as the sister trenches in Saw et al. 2020 (single '
                '0.22 μm filter), and Paoli et al. 2022 label its MAGs "SAWJ20", but that is inferred.',
                f'BioSample {acc}')

    if div in PROJECTS:
        return PROJECTS[div]
    raise KeyError(div)


def build():
    s = samples()
    bs, sra = biosample_attributes(), sra_experiments()
    rows = []
    for _, r in s.iterrows():
        cat, pre, filt, rng, ev, src = classify(r, bs, sra)
        rows.append({"sample": r["Sample name"], "project": r["Division"],
                     "fraction_category": cat, "prefilter_um": pre, "filter_um": filt,
                     "size_range_um": rng, "evidence": ev, "source": src})
    out = pd.DataFrame(rows)
    assert len(out) == 1454 and out["sample"].is_unique
    out.to_csv(OUT, sep="\t", index=False)
    summarise(out, s)


def summarise(out, s):
    m = out.merge(s[["Sample name", "Province code", "Percent mapped"]], left_on="sample", right_on="Sample name")
    print(m["fraction_category"].value_counts().to_string(), "\n")
    print(m.groupby(["project", "fraction_category", "size_range_um"]).size().to_string(), "\n")
    tab = pd.crosstab(m["Province code"], m["fraction_category"], margins=True)
    tab["whole water %"] = (100 * tab[WW] / tab["All"]).round(1)
    print(tab.to_string(), "\n")
    print(pd.crosstab(m["Province code"], m["size_range_um"]).to_string(), "\n")
    up = m["size_range_um"].str.extract(r"-([0-9.]+)$")[0].fillna("none (whole water or unknown)")
    print("upper cut-off (µm):\n" + up.value_counts().to_string() + "\n")
    mixed = [p for p, g in m.groupby("Province code") if {WW, FR} <= set(g["fraction_category"])]
    print("mixed:", mixed, "\n")
    from scipy.stats import mannwhitneyu
    for p in mixed:
        g = m[m["Province code"] == p]
        w, f = g.loc[g.fraction_category == WW, "Percent mapped"], g.loc[g.fraction_category == FR, "Percent mapped"]
        pv = mannwhitneyu(w, f).pvalue if min(len(w), len(f)) > 1 else float("nan")
        print(f"{p}: % mapped median whole {w.median():.1f} (n={len(w)}) vs fractionated {f.median():.1f} "
              f"(n={len(f)}), Mann-Whitney p = {pv:.1g}")


# ---------------------------------------------------------------- collection dates
# `dates` compares File S1 "Collection date" with the BioSample date for all
# 2,132 File S1 rows and writes revision/data/collection_date_fix.tsv.
#
# Rule. Every BioSample date of the plain form YYYY-MM-DD whose day is <= 12 and
# differs from the month (308 rows) appears in File S1 with day and month
# exchanged; no such date with day > 12 or day == month is changed, and no
# timestamped BioSample date (YYYY-MM-DDThh:mm..., 457 eligible) is changed. That
# is the signature of a day-first parse of ISO strings when File S1 was built, so
# for these rows the BioSample date is taken as correct. An independent check is
# added where one exists (date code in the sample title or library name, the
# source paper's sampling window or table, sample order, cruise contiguity).

FILE_S1 = ROOT / "manuscript/Files/File_S1_sample_metadata.xlsx"
DATES_OUT = ROOT / "revision/data/collection_date_fix.tsv"
PAPERS = CACHE / "papers"
MONTHS = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
DATE_KEYS = ["collection_date", "collection date", "event date/time start", "Event Date/Time Start"]

WINDOWS = {  # Division or BioProject -> (start, end, source text)
    "Monterey bloom": ("2016-09-26", "2016-11-16", 'Nowinski et al. 2019: "From September 26 through November 16, 2016"'),
    "Hawaii bloom": ("2015-07-27", "2015-08-03", 'Aylward et al. 2017: "from July 27 to July 31 and August 1 to August 3 of 2015"'),
    "PRJEB22997": ("2014-06-04", "2014-06-17", 'Alneberg et al. 2018: transect cruise "from June 4 to June 17 2014"'),
}
TRENCH = {"KR1111": ("2011-12", "Saw et al. 2020: Izu-Ogasawara samples from R/V Kairei KR11-11 (December 2011)"),
          "KR1219": ("2012-12", "Saw et al. 2020: Japan Trench samples from R/V Kairei KR12-19 (December 2012)"),
          "KR1401": ("2014-01", "Saw et al. 2020: Mariana samples from R/V Kairei KR14-01 (January 2014)")}
SPOT_DATES = {"2012-07-15", "2012-10-19", "2013-01-09", "2013-04-24"}  # Sieradzki et al. 2019


def _swap(d):
    return f"{d[:4]}-{d[8:10]}-{d[5:7]}" if len(d) == 10 else ""


def _biller_dates():
    """BioSample -> (sample name, collection date) from Table 3 of Biller et al. 2018 (PMC XML)."""
    root = ET.fromstring((PAPERS / "PMC6122167.xml").read_bytes())
    out = {}
    for tw in root.iter("table-wrap"):
        if tw.findtext("label") != "Table 3":
            continue
        rows = [["".join(c.itertext()).strip() for c in tr] for tr in tw.iter("tr")]
        h = rows[0]
        for r in rows[1:]:
            if len(r) == len(h):
                d = dict(zip(h, r))
                out[d["NCBI BioSample"]] = (d["Sample name"], d["Collection Date"])
                out.setdefault("_cruise", {}).setdefault(d["Cruise ID"], []).append(d["Collection Date"][:10])
    return out


def _days(a, b):
    import datetime as dt
    return abs((dt.date.fromisoformat(a[:10]) - dt.date.fromisoformat(b[:10])).days)


def _kruger_dates():
    t = (PAPERS / "PMC6794258.txt").read_text()
    m = re.search(r"Thirty-eight surface seawater.{0,1400}", t).group(0)
    return {d.replace("/", "-") for d in re.findall(r"20\d\d/\d\d/\d\d", m)}


def _check(r, b, bsd, s1, sra, ctx):
    """Independent evidence for the BioSample date: (agrees: bool|None, text)."""
    div, bp, title = r["Division"], r["BioProject"], b.get("_title", "")
    m = re.search(r"COGITO_mtgs_(\d{2})(\d{2})(\d{2})", title)
    if m:
        code = f"20{m.group(1)}-{m.group(2)}-{m.group(3)}"
        return code == bsd, f'sample title "{title.split(" - ")[-1]}" encodes {code}'
    if div == "North Sea":
        ok = bsd in ctx["kruger"]
        return ok, f"Krüger et al. 2019 list of sampling dates {'includes' if ok else 'lacks'} {bsd}"
    if r["Sample name"] in ctx["lmo"]:
        code = ctx["lmo"][r["Sample name"]]
        return code == bsd, f"SRA library name LMO_{code[2:4]}{code[5:7]}{code[8:10]} encodes {code}"
    m = re.search(r"(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(20\d\d)", title)
    if m:
        ok = (int(bsd[:4]), int(bsd[5:7])) == (int(m.group(2)), MONTHS[m.group(1)])
        return ok, f'sample title "{title.split(" ")[0]}" gives {m.group(1)} {m.group(2)}'
    for key in (div, bp):
        if key in WINDOWS:
            lo, hi, txt = WINDOWS[key]
            ok = lo <= bsd <= hi
            near = ok or min(_days(bsd, lo), _days(bsd, hi)) <= 1
            where = "inside" if ok else ("one day outside (time zone)" if near else "outside")
            return near, f"{txt}; BioSample date {where} and File S1 date {'inside' if lo <= s1 <= hi else 'outside'} that window"
    sub = b.get("sample_name", "")
    if sub[:6] in TRENCH:
        ym, txt = TRENCH[sub[:6]]
        return bsd.startswith(ym), txt
    if div == "Med. coastal":
        return ctx["sola_monotonic"], ("SOLA sample numbers 1-40 run in BioSample date order (January 2012 to "
                                       "February 2015), File S1 dates do not; Debroas et al. 2022: monthly sampling")
    if div == "Canada Basin":
        return True, ("all ten Canada Basin BioSample dates fall within 2015-10-01 to 2015-10-09 (one JOIS cruise); "
                      "the File S1 dates spread over January to September. Colatriano et al. 2018 say \"September 2015\"")
    acc = r["BioSample"].split(",")[0]
    if acc in ctx["biller"]:
        s, d = ctx["biller"][acc]
        n = _days(d, bsd)
        return n <= 1, (f"Biller et al. 2018 Table 3 gives {d} for {acc} ({s})"
                        + ("" if n == 0 else f", {n} day from the BioSample date (UTC vs local)" if n == 1 else ""))
    cr = b.get("cruise_id", "")
    if cr in ctx["biller"].get("_cruise", {}):
        ds = sorted(ctx["biller"]["_cruise"][cr])
        ok = min(_days(bsd, ds[0]), _days(bsd, ds[-1])) <= 3 or ds[0] <= bsd <= ds[-1]
        span = ds[0] if ds[0] == ds[-1] else f"{ds[0]} to {ds[-1]}"
        return ok, (f"sample not in Biller et al. 2018 Table 3, whose other cruise {cr} samples are dated {span}; "
                    f"BioSample date {'fits' if ok else 'does not fit'}")
    return None, "no independent check available"


def dates():
    import datetime as dt
    f = pd.read_excel(FILE_S1)
    bs, sra = biosample_attributes(), sra_experiments()
    depth = pd.read_csv(DEPTH, sep="\t").set_index("Sample name")
    lmo = {}
    for name, runs in depth.loc[depth["BioProject"] == "PRJNA273799", "Runs analysed"].dropna().items():
        lib = sra[runs.split(",")[0]]["lib_name"]
        if lib.startswith("LMO_"):
            lmo[name] = f"20{lib[4:6]}-{lib[6:8]}-{lib[8:10]}"
    sola = f[f["Division"] == "Med. coastal"].copy()
    sola["n"] = sola["BioSample"].map(lambda a: int(re.search(r"_(\d+)", bs[a]["_title"]).group(1)))
    sola["d"] = sola["BioSample"].map(lambda a: bs[a]["collection date"])
    ctx = {"lmo": lmo, "kruger": _kruger_dates(), "biller": _biller_dates(),
           "sola_monotonic": bool(sola.sort_values("n")["d"].is_monotonic_increasing)}
    hku = pd.read_csv(CACHE / "hku/prjna588686_runs.tsv", sep="\t")
    cao = pd.read_excel(CACHE / "cao2020_supp/TableS1.xlsx", header=2, nrows=60)
    cao_by_pairs = dict(zip(cao["Raw reads (*2)"].astype(int), cao["Sample"]))

    rows = []
    for _, r in f.iterrows():
        acc = str(r["BioSample"]).split(",")[0]
        b = bs.get(acc, {})
        raw = next((b[k] for k in DATE_KEYS if b.get(k)), "")
        s1 = "" if pd.isna(r["Collection date"]) else str(r["Collection date"])[:10]
        m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2})", raw)
        bsd = f"20{m.group(3)}-{int(m.group(1)):02d}-{int(m.group(2)):02d}" if m else raw[:10]
        if s1 == bsd:
            continue
        name = r["Sample name"]
        if r["Division"] == "NS polar":
            lib = name.split("_")[-1]
            spots = hku.loc[hku["lib"].str.startswith(lib + "-"), "spots"]
            caos = cao_by_pairs.get(int(spots.iloc[0]), "not matched") if len(spots) else "not matched"
            rows.append((name, s1, raw, "", "BioSample collection_date 2017-01-01 is shared by every sample under this "
                         "BioSample (one BioSample per pole), so it is a placeholder; Cao et al. 2020 give no per-sample "
                         f"dates. Sample is {caos} in Cao Table S1 (matched by read count), i.e. expedition "
                         f"\"{caos.split('-')[-1] if caos != 'not matched' else '?'}\" with no date.",
                         "unresolved: no per-sample date exists"))
            continue
        if m:  # SPOT, M/D/YY in the BioSample
            ok = bsd in SPOT_DATES
            rows.append((name, s1, raw, bsd, f'BioSample "{raw}" is M/D/YY, ambiguous on its own when the day is <= 12; '
                         f'resolved by the sample title "{b.get("_title")}" and Sieradzki et al. 2019 ("9 January 2013"). '
                         f"File S1 read it as D/M/YY.",
                         "ambiguous BioSample format; resolved by title and paper" if ok else "ambiguous; unresolved"))
            continue
        if re.fullmatch(r"\d{4}-\d{2}", raw):  # month only (western subarctic Pacific)
            if s1.startswith(raw):
                continue  # consistent at the resolution of the BioSample
            sw = _swap(s1)
            fits = sw.startswith(raw)
            rows.append((name, s1, raw, raw, f"BioSample gives month only ({raw}); Li et al. 2018: samples collected "
                         f'"in June 2014". File S1 day cannot be checked; read as a day/month swap it would be {sw}, '
                         f"which {'fits' if fits else 'does not fit'} June 2014. Corrected to the month only.",
                         "ambiguous: day not recoverable from BioSample or paper"))
            continue
        if _swap(s1) == bsd:
            ok, txt = _check(r, b, bsd, s1, sra, ctx)
            status = {True: "swap: BioSample correct, independent check agrees",
                      False: "swap: BioSample correct by the parse rule, but the independent check disagrees",
                      None: "swap: BioSample correct by the parse rule; no independent check"}[ok]
            rows.append((name, s1, raw, bsd, f"File S1 has day and month exchanged (day-first parse of an ISO date). "
                         f"Check: {txt}.", status))
            continue
        # anything else
        rows.append((name, s1, raw, bsd, "File S1 and BioSample differ by more than a day/month swap; BioSample taken, "
                     "no independent check (File S1 looks like the month padded to day 01)" if s1.endswith("-01") else
                     "File S1 and BioSample differ; BioSample taken, no independent check.",
                     "other mismatch: BioSample taken, low confidence"))
    out = pd.DataFrame(rows, columns=["sample", "file_s1_date", "biosample_date", "corrected_date", "evidence", "status"])
    inc = f.set_index("Sample name")["Included in final analysis"]
    out["included_in_final_analysis"] = out["sample"].map(inc)
    out.to_csv(DATES_OUT, sep="\t", index=False)
    print(len(out), "rows")
    print(out.groupby(["status", "included_in_final_analysis"]).size().to_string())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "fetch":
        fetch()
    elif cmd == "build":
        build()
    elif cmd == "dates":
        dates()
