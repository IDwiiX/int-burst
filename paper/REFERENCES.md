# References: how each was verified (2026-12-08)

DBLP refused automated requests (a bot challenge), so the check used each DOI's
registered metadata instead. Crossref (`api.crossref.org/works/<doi>`) returned
the title, authors, venue and year, and they matched. The BibTeX came from
`doi.org` content negotiation. The raw responses were kept in the session
scratchpad, not in the repository.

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
| aickin1996holm | 10.2105/AJPH.86.5.726 | AJPH 1996 (cited for Holm's procedure in place of Holm 1979) |

**What the four reviewer-named papers do.** Crossref has no abstracts for
these, so their content was read from web search results:
- **QALL:** queue occupancy and trend for load balancing in the data plane.
- **HINT:** INT for learning-based congestion control at end hosts.
- **NTP-INT:** traffic prediction drives probe path planning.
- **P4InfoSen-INT:** each switch decides whether to add telemetry, by its
  information content.

All four are relevant and cited in the related work. Only these one-line
descriptions are used.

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

## Could not be verified: not cited

- **Holm, S. (1979).** "A simple sequentially rejective multiple test
  procedure", Scand. J. Statist. 6(2):65–70.
  - The JSTOR page served a bot challenge.
  - The DOI 10.2307/4615733, given by a web search result, does not resolve
    (doi.org 404, Crossref 404).
  - Aickin & Gensler (1996), which is verified, is cited for the procedure
    instead.
- **Kim, C. et al.**, "In-band Network Telemetry via Programmable Dataplanes",
  SIGCOMM 2015 demo.
  - The SIGCOMM 2015 demos page returns 404.
  - The ACM DL search refused the request (403).
  - The INT specification is cited for INT instead.
