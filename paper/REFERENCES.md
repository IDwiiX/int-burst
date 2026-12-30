# References: how each was verified

First checked 2026-12-08, updated 2026-12-08 (Phase 2 revision).

DBLP refused automated requests (a bot challenge), so the check used each DOI's
registered metadata instead. Crossref (`api.crossref.org/works/<doi>`) returned
the title, authors, venue and year, and they matched. The BibTeX came from
`doi.org` content negotiation. The raw responses were kept in the session
scratchpad, not in the repository.

Abstracts came from OpenAlex (`api.openalex.org/works/doi:<doi>`, which
rebuilds them from its inverted index) and Semantic Scholar
(`api.semanticscholar.org/graph/v1/paper/DOI:<doi>`). Where both had one, they
agreed word for word, except as noted.

## Verified, with DOI

| Key | DOI | Venue |
|---|---|---|
| zhang2017microbursts | 10.1145/3131365.3131375 | IMC 2017 |
| joshi2018burstradar | 10.1145/3265723.3265731 | APSys 2018 |
| chen2019conquest | 10.1145/3359989.3365408 | CoNEXT 2019 |
| li2019hpcc | 10.1145/3341302.3342085 | SIGCOMM 2019 |
| basat2020pint | 10.1145/3387514.3405894 | SIGCOMM 2020 (Crossref misspells an author, "Minian" for Minlan Yu; corrected) |
| kaul2012aoi | 10.1109/INFCOM.2012.6195689 | INFOCOM 2012 |
| yates2021aoi | 10.1109/JSAC.2021.3065072 | IEEE JSAC 2021 |
| bosshart2014p4 | 10.1145/2656877.2656890 | CCR 2014 |
| schuirmann1987tost | 10.1007/BF01068419 | J. Pharmacokinet. Biopharm. 1987 |
| hoiland2018xdp | 10.1145/3281411.3281443 | CoNEXT 2018 |
| lantz2010mininet | 10.1145/1868447.1868466 | HotNets 2010 |
| rasley2014planck | 10.1145/2619239.2626310 | SIGCOMM 2014 |
| liu2024qall | 10.1109/TNSM.2023.3345862 | IEEE TNSM 2024 (named by a reviewer) |
| sacco2023hint | 10.1109/HPSR57248.2023.10147977 | HPSR 2023 (named by a reviewer) |
| zhang2025ntpint | 10.1016/j.jnca.2025.104265 | JNCA 2025 (named by a reviewer) |
| xu2024infosen | 10.1109/TNET.2024.3448244 | IEEE/ACM ToN 2024 ("Information-Sensitive INT", named by a reviewer) |
| tan2021intsurvey | 10.1016/j.comnet.2020.107763 | Computer Networks 2021 |

Aickin & Gensler (1996, AJPH, 10.2105/AJPH.86.5.726) was cited for Holm's
procedure in the first draft. It is dropped now that Holm (1979) is cited, as
it added nothing for this paper.

## Closest prior work: metadata checked, papers not read, not cited yet

Added 2026-12-31 after an outside review. Title, authors, venue, year and pages
come from Crossref (`api.crossref.org/works/<doi>`), which lists no retraction
or update for any of them. **No sentence about these papers may be written
until its PDF has been read**; then page numbers go here.

| Key | DOI | Venue | PDF |
|---|---|---|---|
| zhu2016ecn | 10.1145/2999572.2999593 | CoNEXT 2016 (Crossref gives only "ECN or Delay"; the subtitle is the review's) | not read |
| kim2026freshint | 10.1109/INFOCOM59046.2026.11571376 | INFOCOM 2026 | not read |
| zhong2025fint | 10.1109/TNSM.2024.3500586 | IEEE TNSM 22(2), 2025 | not read |
| haxhibeqiri2021aoi | 10.1109/WiMob52687.2021.9606407 | WiMob 2021 | not read |
| sacco2023hint | 10.1109/HPSR57248.2023.10147977 | HPSR 2023 (already cited, from its abstract) | not read |

## The four reviewer-named papers: abstracts (verbatim)

The related work states only what these abstracts say. The positioning table
(Table 1) that used them was cut on 2026-12-31 for space; its notes are kept
below for a later table.

### QALL (liu2024qall)

Source: Semantic Scholar. OpenAlex has the same text, except "web search" for
"Web search" and "perpacket" for "per-packet".

> Existing load-balancing methods used in data center networks involve some shortcomings such as excessively large decision delays during reactions to microbursts and large overheads involved in active probing. Programmable data planes have provided new opportunities for local decision-making on switches to address these issues. We observe that queue behavior (i.e., queue occupancy, queuing trend, and dequeue time interval) in switches can reflect the current or future congestion degree on a network. Furthermore, following data-driven experiments, we found an accurate fitting function of congestion degree to queue behavior. Thus, we propose an in-network load-balancing scheme based on a programmable switch, called queue-behavior-aware localized load balancing (QALL). In QALL, each switch independently selects egress ports probabilistically according to fine-grained-measured local queue behavior. The key concept of QALL is to take account the evolutionary process of reaching the current queue state into its decision basis for load balancing. Experimental results under actual DCN workloads (including Web search and data mining workloads) demonstrate the effectiveness of QALL. In terms of flow completion time, decision delay, network shock, load sharing accuracy, and packet reordering, QALL outperformed recent per-packet (DRILL), per-flowlet (LetFlow and CONGA), and per-flow (ECMP) load balancers, particularly under heavy load. For example, under asymmetrical topology with 90% load level, the flow completion time of QALL was lower than that of ECMP, LetFlow, CONGA, and DRILL by up to 54.7%, 46.5%, 38.9%, and 18.9%, respectively.

### HINT (sacco2023hint)

Source: OpenAlex and Semantic Scholar, identical.

> Years of research on congestion controls have highlighted how end-to-end and in-network protocols might perform poorly in some contexts. Recent advances in data plane network programmability could also bring advantages in transport protocols, enabling mining and processing in-network congestion signals. However, the new machine learning-based congestion control class has only partially used data from the network, favoring a more sophisticated model design but neglecting possibly precious pieces of data. In this paper, we present HINT, an in-band network telemetry architecture designed to provide insights into network congestion to the end-host TCP algorithm during the learning process. In particular, the key idea is to adapt switches’ behavior via P4 and instruct them to insert simple device information, such as processing delay and queue occupancy, directly into transferred packets. Initial experimental results show that this approach comes with a little network overhead but can improve the visibility and, consequently, the accuracy of TCP decisions of the end-host. At the same time, the programmability of both switches and hosts also enables customization of the default behavior as the user’s needs change.

### NTP-INT (zhang2025ntpint)

Source: **the arXiv preprint, not the journal article.** This is arXiv
2502.12834v1 (submitted 2025-02-18), from the arXiv API.
- Neither OpenAlex nor Semantic Scholar has an abstract for the JNCA DOI.
- ScienceDirect refused an automated fetch (HTTP 403).
- The journal version's abstract may differ. Please check it on the DOI page
  before submission.
- The arXiv text writes the percent sign as the TeX escape `50\%`; it is
  shown here as "50%".

> In-band network telemetry (INT) is essential to network management due to its real-time visibility. However, because of the rapid increase in network devices and services, it has become crucial to have targeted access to detailed network information in a dynamic network environment. This paper proposes an intelligent network telemetry system called NTP-INT to obtain more fine-grained network information on high-load switches. Specifically, NTP-INT consists of three modules: network traffic prediction module, network pruning module, and probe path planning module. Firstly, the network traffic prediction module adopts a Multi-Temporal Graph Neural Network (MTGNN) to predict future network traffic and identify high-load switches. Then, we design the network pruning algorithm to generate a subnetwork covering all high-load switches to reduce the complexity of probe path planning. Finally, the probe path planning module uses an attention-mechanism-based deep reinforcement learning (DEL) model to plan efficient probe paths in the network slice. The experimental results demonstrate that NTP-INT can acquire more precise network information on high-load switches while decreasing the control overhead by 50%.

### Information-Sensitive INT, "P4InfoSen-INT" (xu2024infosen)

Source: OpenAlex and Semantic Scholar, identical.

> With the development of programmable data plane (PDP), in-band network telemetry (INT) has become a promising network monitoring technique to visualize network operations in a fine-grained and real-time way. In this work, to better balance the tradeoff between INT overheads and monitoring accuracy, we design and optimize an information-sensitive INT system (namely, P4InfoSen-INT), which makes each PDP switch decide locally whether and what type(s) of telemetry data should be inserted in a packet based on the “information content” of the data, and implement it in P4-based PDP switches. We first realize the basic principle of P4InfoSen-INT with P4 programs. Then, we propose algorithms to estimate the information content of telemetry data accurately in a dynamic network and optimize the tradeoff between INT overheads and monitoring accuracy. Finally, we further optimize the implementation of P4InfoSen-INT by proposing table merging to reduce stage occupation in each switch. Experimental results verify that our proposed P4InfoSen-INT can balance the tradeoff between INT overheads and monitoring accuracy better than existing benchmarks.

### What the table's timing column says for these four

| Paper | Timing column | Why |
|---|---|---|
| QALL | "decision delay (a metric)" | The abstract names decision delay among the metrics, and says queue behavior reflects "current or future congestion". It says nothing about the age of the readings. |
| HINT | "not stated" | The abstract mentions inserting "processing delay" as a telemetry field, but no analysis of timing. |
| NTP-INT | "not stated" | The arXiv abstract mentions "real-time visibility" only. |
| InfoSen-INT | "not stated" | The abstract mentions "real-time" only. |

## Timing column, other rows: the abstract sentences used

All from OpenAlex.

| Paper | Sentence |
|---|---|
| HPCC | "By addressing challenges such as delayed INT information during congestion and overreac-tion to INT information, HPCC can quickly converge…" |
| PINT | Nothing on timing, so "not stated". |
| ConQuest | "ConQuest can identify contributing flows with 90% precision on a 1 ms timescale" |
| BurstRadar | "microbursts are unpredictable and typically last for 10's or 100's of μs" |
| Planck | "extract network information at 280 µs--7 ms timescales on a 1 Gbps commodity switch" |
| Kaul et al. (AoI) | "we employ a time-average age metric for the performance evaluation of status update systems" |
| INT specification | No abstract, so "not stated". |

## Verified, no DOI exists

- **int21**, INT Dataplane Specification v2.1 (P4.org Applications WG,
  2020-11-11). Read in the Web Archive copy of the p4.org PDF:
  - the title page matches;
  - Section 3.1 defines INT-XD, INT-MX and INT-MD;
  - it says INT-XD "was also known as 'Postcard' mode".

  The p4.org URL now returns 404, and archive.p4.org did not answer.
- **ke2017lightgbm**, LightGBM, NIPS 2017, pages 3146–3154. Verified in the
  proceedings metadata (papers.nips.cc), and the PDF URL answers.
- **bmv2**, BMv2 software. The repository URL answers. The version used is
  taken from the run records.

## Cited at the author's instruction, not verified online

- **holm1979.** Holm, S., "A simple sequentially rejective multiple test
  procedure", Scandinavian Journal of Statistics 6(2):65–70, 1979. It is cited
  without a DOI, with the details the author gave.
  - The JSTOR page served a bot challenge.
  - The DOI 10.2307/4615733, given by a web search result, does not resolve
    (doi.org 404, Crossref 404).

## Could not be verified: not cited

- **Kim, C. et al.**, "In-band Network Telemetry via Programmable Dataplanes",
  SIGCOMM 2015 demo.
  - The SIGCOMM 2015 demos page returns 404.
  - The ACM DL search refused the request (403).
  - The INT specification is cited for INT instead.
