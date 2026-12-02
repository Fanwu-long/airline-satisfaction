# External data access audit

Audit performed during the controlled-study preparation, 2026-12-02. Only metadata and
one-row endpoints were requested; no dataset or codebook body was downloaded. This does
not establish data validity or compatibility with the airline survey target.

| Source | Request | Observation |
|---|---|---|
| [2016 official catalogue](https://catalog.data.gov/dataset/2016-sfo-customer-survey) | Data.gov catalogue | HTTP200; dataset id t3vr-buhp |
| [2017 official catalogue](https://catalog.data.gov/dataset/2017-sfo-customer-survey) | Data.gov catalogue | HTTP200; dataset id nnh5-5rwz |
| [2017 JSON sample](https://data.sf.gov/resource/nnh5-5rwz.json?$limit=1) | 1 row | HTTP403; no records |
| [2016 old-domain CSV](https://data.sfgov.org/resource/t3vr-buhp.csv?$limit=1) | 1 row | Tool refused automatic cross-origin redirect to data.sf.gov; no records |
| [2016 current CSV](https://data.sf.gov/resource/t3vr-buhp.csv?$limit=1) | 1 row | HTTP403; no records |
| [Official hosted catalogue search](https://api.us.socrata.com/api/catalog/v1?domains=data.sf.gov,data.sfgov.org&q=SFO%20Customer%20Survey&limit=10) | 10 catalogue entries | HTTP403; newer survey years not verified |

Both Data.gov JSON-LD records declare PDDL1.0, not CC0. This is the catalogue declaration;
source-site terms, attachments and codebook applicability still require checking. A 2024
metadata-modification date must not be presented as a 2024 survey.

The catalogue describes airport facilities, services and amenities. This differs from
an airline passenger-satisfaction target. Even successful access would not automatically
create a valid same-task external test. A separate SFO2016-to-2017 study would require
checking common questions, target semantics, special missing values, weights and sampling.

Catalogue-listed full export links (not requested in this audit):
- https://data.sf.gov/api/v3/views/t3vr-buhp/export.csv?accessType=DOWNLOAD
- https://data.sf.gov/api/v3/views/nnh5-5rwz/export.csv?accessType=DOWNLOAD

Do not infer that these untested full-export endpoints also return403, or that the datasets
are permanently inaccessible to everyone. Next step: obtain a small official sample and
matching codebook through the official catalogue/browser or contact the data steward.
Do not silently substitute an unverified mirror.
