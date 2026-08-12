# UTS Research Intelligence Platform

A data platform that measures, benchmarks, and explores university research
performance, built on UTS's own publicly available research output.

I got interested in how universities evaluate research performance (scale,
impact, collaboration, and emerging topic areas) after seeing UTS's Research
Office post an internship on exactly this problem (designing research KPIs
from data). I wanted to show working capability in the specific areas the
role names: bibliometric analysis, network analysis, and NLP, rather than
just claim familiarity, so I built a small end-to-end platform using UTS's
own OpenAlex data as the test case.

## What it does

| Module | Question it answers | Techniques |
|---|---|---|
| 1. Research KPI Analytics | How productive and impactful is UTS's research, and how has it changed? | h-index/i10-index, citation trends, FWCI-style proxy, open-access rate |
| 2. Collaboration Network Analysis | Who does UTS collaborate with, and how is that structured? | Co-authorship graphs, centrality, Louvain community detection |
| 3. Research Topic Discovery | What is UTS actually researching, and what's growing? | BERTopic topic modeling, LDA baseline, topic trends over time |
| 4. Interactive Dashboard | Bringing 1–3 together for exploration | Power BI |

## Dashboard

Built in Power BI, reading from tables exported by the notebooks below.

**Overview**: headline KPIs, filterable by year.
![Overview](dashboard/screenshots/01_overview.png)

**Trends**: open access and international collaboration rate over time, plus citations by year.
![Trends](dashboard/screenshots/02_trends.png)

**Collaboration Network**: top external partners and how UTS's collaborators cluster together.
![Collaboration Network](dashboard/screenshots/03_collaboration_network.png)

**Research Topics**: topic volumes and trends over time (BERTopic).
![Research Topics](dashboard/screenshots/04_research_topics.png)

**Topic × Collaboration**: which research areas are run by one team vs. spread across many.
![Topic x Collaboration](dashboard/screenshots/05_topic_x_collaboration.png)

The `.pbix` file itself isn't in this repo (it's a large binary that embeds
the full dataset, not something git handles well). Happy to share it on
request.

**Why it's not a live connection.** The dashboard reads from static exported
tables, not a live pull from OpenAlex, and that's deliberate rather than a
shortcut. The network analysis and topic modeling need real Python libraries
(`networkx`, `bertopic`, `sentence-transformers`) that Power BI can't run
inside a normal refresh. The topic modeling step alone takes 15–20 minutes
on this dataset. If this needed to stay current over time, the right way to
do it would be a scheduled job that reruns the pipeline periodically (say,
monthly) and points the dashboard at whatever the latest export is, rather
than a real-time connection. That's also basically how production BI
systems are usually built anyway: the heavy data processing and the
reporting layer are separate things.

### Example findings (worked examples)
- **Which research topics grew fastest 2020–2025?** → see `notebooks/02_bibliometrics.ipynb`, "Decision-question example" cell.
- **Which institutions does UTS collaborate with most, and how international is that?** → see `notebooks/03_network_analysis.ipynb`.
- **Do collaboration clusters correspond to research topic clusters?** → `src/nlp_topics.py::link_topics_to_communities`; see "Key findings" below for the result.

## Data source and limitations

Data is pulled from the [OpenAlex API](https://openalex.org) (UTS institution
ID `I114017466`), a free, open scholarly database. This is a **methodology
demonstration, not an authoritative audit** of UTS's research performance.
Be aware of:

- **Affiliation attribution gaps**: institutional publication counts in
  OpenAlex can undercount vs. Scopus/Web of Science, especially for older
  papers, due to incomplete affiliation metadata.
- **Author disambiguation noise**: common names and authors without ORCIDs
  can be merged or split incorrectly. The author-level network (Module 2)
  is more affected by this than the institution-level network. Treat the
  institution-level view as primary.
- **Abstract coverage is partial** (~87% database-wide, lower for older
  works), so Module 3 restricts to 2018+ and reports its own coverage rate.
- **The FWCI-style metric in Module 1 is a proxy**, normalized against this
  dataset's own topic/year means, not a true world-average benchmark like
  SciVal's FWCI, which uses a fixed citation window and proprietary field
  definitions.
- **The h-index and i10-index computed in Module 1 are windowed to
  2015–2025** (384 and 28,726 respectively), so they don't match the
  all-time figures OpenAlex reports for UTS as an institution (572 and
  83,659); the gap is scope, not a data-quality issue.
- **"Unknown" is not a real topic.** In the OpenAlex-taxonomy growth
  analysis, works with no assigned topic are grouped under "Unknown" and
  excluded from the topic-growth findings below.
- **~40% of abstracts don't cleanly fit a single BERTopic topic** (labelled
  as outliers). This is normal for a corpus spanning an entire university's
  output across every discipline, not a modeling failure.
- **Citations drop sharply for 2023–2025 in the trend charts. This is
  citation lag, not declining impact.** Papers need time after publication
  to accumulate citations, so recent years always look artificially low in
  any citation-over-time chart. Don't read the recent downward slope as a
  real decline.

## Repository structure
```
uts-research-intelligence/
├── README.md
├── requirements.txt
├── .env.example          # copy to .env and add your free OpenAlex API key
├── src/
│   ├── openalex_client.py   # data collection + caching
│   ├── metrics.py            # Module 1
│   ├── networks.py           # Module 2
│   └── nlp_topics.py         # Module 3
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_bibliometrics.ipynb
│   ├── 03_network_analysis.ipynb
│   └── 04_nlp_topics.ipynb
├── data/
│   ├── raw/               # cached OpenAlex JSON (gitignored)
│   └── processed/         # tidy parquet files (gitignored)
├── figures/                # exported charts + interactive network HTML
└── dashboard/              # Module 4: Power BI
    └── screenshots/        # dashboard page screenshots, used in this README
```

## How to reproduce

1. Get a free OpenAlex API key (30 seconds, no card required): https://openalex.org/settings/api
2. `cp .env.example .env` and paste your key in
3. `pip install -r requirements.txt`
4. Run the notebooks in order: `01_data_collection` → `02_bibliometrics` → `03_network_analysis` → `04_nlp_topics`

## Key findings

Based on 63,514 UTS-affiliated works from OpenAlex (2015–2025):

**Scale & impact**
- 1,749,315 total citations (mean 27.5 per work); computed h-index of 384
  and i10-index of 28,726 within this window (see caveat above on why these
  don't match OpenAlex's all-time figures for UTS).
- 61.7% of works have at least one international co-author, and 53.8% are
  open access.

**Collaboration network**
- UTS's institution-level collaboration network is a single fully-connected
  component: 14,359 partner institutions, 549,006 collaboration edges, and
  a giant-component share of 100%. No isolated pockets: every institution
  UTS has worked with links back into one network.
- Strongest partners by collaboration volume: **The University of Sydney**,
  **UNSW Sydney**, and **The University of Melbourne** lead domestically;
  **Chinese Academy of Sciences**, **Shanghai Jiao Tong University**, and
  **Zhejiang University** are UTS's most-connected international partners,
  reflecting a genuinely global, not just domestic, collaboration footprint.
- Being connected isn't the same as being evenly spread out: connectivity
  (everything reachable from everything else) and community structure (how
  tightly things cluster) are different properties. Louvain community
  detection finds one dominant cluster of 6,700 institutions (out of
  14,359), meaning UTS's collaborators are concentrated around a single
  well-connected global core rather than fragmented into many separate
  cliques.
- The author-level network (40,713 individual co-authors) is noisier, as
  expected, but still 94.5% sits in one giant connected component.

**Research topics**
- By OpenAlex's own topic taxonomy (a separate classification system from
  the BERTopic results below, so don't expect the two lists to line up one
  to one), UTS's highest-volume research areas are Membrane Separation
  Technologies, Coral & Marine Ecosystems, Antenna Design, Privacy-
  Preserving Technologies, and Recommender Systems.
- Fastest-growing topics 2020→2025: **Advancements in Battery Materials**
  shows the most substantial growth with real scale (28→50 works/year,
  +22), alongside faster but smaller-base growth in AI in Healthcare/
  Education (4→42) and Microplastics & Plastic Pollution (3→23).
- An independent, unsupervised BERTopic model (34,498 abstracts, 2018+)
  found 68 coherent topics, largely corroborating the OpenAlex taxonomy
  without being told what to look for: cancer/patient care, battery &
  quantum materials, ML/graph learning, antenna engineering, and coral reef
  ecology all emerged independently from both methods.

**Do collaboration clusters correspond to research topic clusters?**
Cross-tabulating each work's BERTopic topic against its first author's
Louvain community (from Module 2's author network) shows a clear split:
- **Specialized, technical topics are concentrated in one collaboration
  cluster**: antenna/RF engineering (74.6% of its works trace to a single
  community), wireless communications & sensing (69.9%), and coral reef
  ecology (66.5%). These read as the output of a small number of tightly
  knit research teams.
- **Broad, common topics are spread across many separate collaboration
  groups**: patient care/oncology (26.1%), urban water & climate (25.6%),
  and general ML/graph learning (35.4%) are each pursued independently by
  many disconnected teams university-wide, rather than owned by one group.
- In short: niche technical specialties at UTS map onto specific research
  groups, while broad application areas cut across many groups working
  independently. (Coverage note: this cross-tab matches works to a
  collaboration community via each work's first author, and only covers
  the ~80% of works whose first author appears in the author network; see
  `src/nlp_topics.py::link_topics_to_communities`.)

## What actually happened while building this

The numbers above are the end result, but this went through a few rounds of
being wrong first, and I'm writing that down here because I think it's more
honest than pretending the first run was the final one.

The first full data pull only got 10,000 of UTS's works. I didn't catch it
until I compared the total against UTS's own OpenAlex page and it looked
way too low. Turned out to be a default page limit buried inside the API
pagination library, not something that throws an error; it just quietly
stops. Re-pulling the real number (63,514 works) meant re-running
everything downstream, and that's when two more problems showed up that
hadn't been visible at the smaller sample size:

- The topic model broke at the larger scale. Clustering settings that
  worked fine on 5,000-odd abstracts collapsed 62% of the full
  34,498-abstract corpus into one meaningless catch-all "topic" whose top
  words were just "the," "and," "of." Needed different clustering
  parameters to fix, tuned for the actual dataset size.
- A visualization step in the network analysis notebook was silently
  corrupting numbers used later in the same notebook. Building a subgraph
  for the interactive plot and rendering it with pyvis was quietly
  deleting data from the *original* graph too, because the subgraph was a
  live view of it rather than a separate copy. The centrality numbers in
  two different cells didn't match each other, which is how it got caught.

There was also a "wow" cross-module finding in the original plan, whether
UTS's collaboration clusters line up with its research topic clusters, that
had never actually been run. The function for it existed in the code but
was never called from any notebook, and once I tried wiring it in, it had
its own bug too. That's the "Topic × Collaboration" result in the findings
above and in the dashboard; it's real now.

None of this is dressed up to look good. It's just what happened. If
anything, I think it's a fair argument for including it: catching that
this kind of thing is wrong, and fixing it before presenting the results,
matters more than getting a clean run on the first try.

## Author

Zareen Shyma, Master of IT (Extension), Data Analytics, UTS.
[LinkedIn](https://www.linkedin.com/in/zareen-shyma) · zareen.shyma17@gmail.com
