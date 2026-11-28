# Cross-radar identification of a repeated gesture

In a four-way retrieval task, true-pair regularized CCA selected the correct indexed recording 31.40% of the time. The identical algorithm trained on shifted pairs reached 28.81%, and direct nine-bin activity-profile similarity reached 28.65%. A uniform choice would yield 25%. The true-pair advantage was 2.58 percentage points over shifted CCA (four of four people) and 2.75 points over activity alone (three of four). Both differences fell below the 5-point spending criterion, and absolute retrieval fell below 40%. The tested configuration is closed. [Prospective screen](../../research/cloud_20261128_event_retrieval/SCREEN.md)

| Source person | True CCA (%) | Shifted CCA (%) | Activity cosine (%) |
|---|---|---|---|
| 3 | 31.7500 | 28.9167 | 29.3333 |
| 4 | 27.8333 | 27.0833 | 25.6667 |
| 5 | 32.8333 | 30.0000 | 26.2500 |
| 6 | 33.1667 | 29.2500 | 33.3333 |
| Mean | 31.3958 | 28.8125 | 28.6458 |

These are recording-retrieval rates under a constructed gallery. Gesture recognition accuracy was not measured. Ten nonempty gestures, four source people, 20 recordings per cell, three receiver pairs and both directions gave 4,800 queries from 800 unique recordings. Queries share recordings and galleries. For each query the three alternatives came from the same person and gesture, selecting similar gallery energy and activity duration among eight nearby repeat indices. The mean standardized nuisance distance fell from 1.652 before matching to 0.925 after matching. File position provides the clip identity. The data do not establish hardware frame synchrony or independence from session drift. [Cell and direction results](SOURCE_CHECK.json) · [Dataset](https://doi.org/10.1038/s41597-021-00876-0)

The initial pilot stopped at a block check before any retrieval outcome. An earlier short block offsets later identifiers for person 6, so integer division by 100 was an invalid membership test. The repaired check matches canonical person/gesture IDs and verifies consecutive positions in every complete cell. Within-cell index distances and every protocol setting were preserved. The failed pilot was not timed. The repaired pilot took 2.18 s wall. Production and independent replay took 2.28 and 2.66 s. All features, model states and scores replayed byte-for-byte. All 57,600 candidate scores and every gallery were independently reconstructed. The 2,170,431-byte private archive passed raw readback before summary release. [Implementation](../../research/cloud_20261128_event_retrieval/screen.py) · [Audit](AUDIT.json) · [Costs](COST.json) · [Private readback](PRIVATE_READBACK.json)
