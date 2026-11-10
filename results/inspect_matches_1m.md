# What HNSW misses at 1M distinct profiles

Exact top 10 (full scan) vs HNSW (`m=16, ef_construction=64`) at `ef_search` 40 and 100. ✓ = HNSW also returned this profile, ✗ = missed. Similarity is cosine similarity (1 = same meaning).

## 1. "someone who knows machine learning and worked on chatbots"

| # | Similarity | ef=40 | ef=100 | Field | Bio |
|---|---|---|---|---|---|
| 1 | 0.615 | ✗ | ✗ | Customer service representative | Habiba Tames, a seasoned customer‑service professional with over twenty years of front‑line experience, combi… |
| 2 | 0.604 | ✗ | ✗ | Customer service representative | Darrell Singleton, a 31‑year‑old customer‑service specialist, merges meticulous data‑entry expertise with emp… |
| 3 | 0.603 | ✓ | ✓ | Computer occupation | Claire Gaddy, a full‑stack software engineer with deep expertise in Python, React, and AWS, channels a love f… |
| 4 | 0.598 | ✗ | ✗ | Computer support specialist | Donte Chatman is a seasoned technical support specialist with deep expertise in multi‑platform troubleshootin… |
| 5 | 0.595 | ✗ | ✗ | Customer service representative | Virginia Parmar, a 37‑year‑old customer service specialist with a knack for empathy and conflict de‑escalatio… |
| 6 | 0.591 | ✓ | ✓ | Computer occupation | Tameka Pena, a 27‑year‑old full‑stack web developer and UI/UX designer, blends expertise in Python, React, an… |
| 7 | 0.590 | ✗ | ✗ | Not in workforce | Keith Chatman is an aspiring robotics club leader who melds strategic gaming tactics with hands‑on engineerin… |
| 8 | 0.589 | ✓ | ✓ | Computer occupation | Orlando Martinez, a 32‑year‑old software engineer with deep expertise in Python, JavaScript, C++ and generati… |
| 9 | 0.587 | ✗ | ✗ | Not in workforce | Vasantha Patel, a 15-year-old aspiring robotics tinkerer, merges a talent for assembling autonomous bots with… |
| 10 | 0.587 | ✗ | ✗ | Computer support specialist | Amit Perlman, a seasoned computer support specialist skilled in hardware troubleshooting, Active Directory ma… |

Returned instead at ef_search=40 (not in the exact top 10):

- 0.584 · Computer occupation · Ronald Foster, a 26‑year‑old full‑stack developer known for crafting scalable JavaScript‑centric web applicat…
- 0.580 · Computer occupation · Cody Johnson, a 28‑year‑old full‑stack software engineer, balances a love for clean, test‑driven code in Pyth…
- 0.580 · Computer occupation · Christina Delmore is a full‑stack software engineer who blends Python, JavaScript, and machine‑learning exper…
- 0.573 · Computer occupation · Ronald Lumpkin is a full‑stack engineer fluent in Python, JavaScript, React and Node.js who weaves machine‑le…
- 0.572 · Computer occupation · Lance Merchant, an organized full‑stack software engineer proficient in Python, Node.js, React, and Java, cha…
- 0.569 · Computer occupation · Wilfrid Vermillion, a 33‑year‑old full‑stack and cloud‑native engineer, blends Python, TypeScript, Docker, an…
- 0.567 · Computer occupation · Katie Kim, a 22-year-old full-stack developer, channels their methodical organization and relentless curiosit…

Returned instead at ef_search=100 (not in the exact top 10):

- 0.584 · Computer occupation · Ronald Foster, a 26‑year‑old full‑stack developer known for crafting scalable JavaScript‑centric web applicat…
- 0.580 · Computer occupation · Cody Johnson, a 28‑year‑old full‑stack software engineer, balances a love for clean, test‑driven code in Pyth…
- 0.580 · Computer occupation · Christina Delmore is a full‑stack software engineer who blends Python, JavaScript, and machine‑learning exper…
- 0.577 · Computer occupation · Jose Abreut is a versatile software engineer specializing in rapid prototyping with Python, JavaScript, and C…
- 0.573 · Computer occupation · Ronald Lumpkin is a full‑stack engineer fluent in Python, JavaScript, React and Node.js who weaves machine‑le…
- 0.572 · Computer occupation · Lance Merchant, an organized full‑stack software engineer proficient in Python, Node.js, React, and Java, cha…
- 0.571 · Computer / information research scientist · Alexa Demezzo, an accomplished computer and information research scientist, leverages Python, R, and C++ expe…

## 2. "natural language processing research"

| # | Similarity | ef=40 | ef=100 | Field | Bio |
|---|---|---|---|---|---|
| 1 | 0.501 | ✗ | ✗ | Computer / information research scientist | Lillian Edwards, an experienced digital humanities research scientist, blends natural language processing and… |
| 2 | 0.357 | ✓ | ✓ | Technical writer | Chelsea Robinson is a seasoned technical writer who translates complex software concepts into clear, user-fri… |
| 3 | 0.351 | ✗ | ✗ | Proofreader / copy marker | Norman Nunez, a meticulous proofreader with a razor‑sharp eye for linguistic detail, leverages the Chicago Ma… |
| 4 | 0.346 | ✗ | ✗ | Customer service representative | A detail‑oriented bilingual customer service specialist, Nereida Rivera showcases an expertise in Zendesk and… |
| 5 | 0.346 | ✗ | ✗ | Computer / information research scientist | Hender Bartolomey is an emerging AI researcher who leverages Python, C++, and cloud‑native pipelines to build… |
| 6 | 0.338 | ✓ | ✓ | Technical writer | Carmen Nieves is a senior technical writer with fifteen years of experience delivering clear, structured docu… |
| 7 | 0.337 | ✓ | ✓ | Technical writer | Rosmery Colina, a seasoned technical writer with fifteen years of experience in regulated industries, leverag… |
| 8 | 0.336 | ✗ | ✗ | Computer support specialist | Elpidio Louis is a 32‑year‑old IT support specialist who leverages his bilingual fluency, methodical troubles… |
| 9 | 0.335 | ✓ | ✓ | Technical writer | Sandra Harris is a senior technical writer who translates complex technology into clear, user‑friendly docume… |
| 10 | 0.334 | ✗ | ✗ | Computer / information research scientist | Emily Joyce is a senior research scientist who fuses machine learning, natural language processing, and stati… |

Returned instead at ef_search=40 (not in the exact top 10):

- 0.334 · Technical writer · Cindy Franklin leverages her STEM background, mastery of DITA XML and MadCap Flare, and a fiercely competitiv…
- 0.319 · Technical writer · Hyun Wu, a senior technical writer with 12 years of experience, transforms dense API specs into clear DITA‑ba…
- 0.319 · Technical writer · Naomi Majer, a meticulous technical writer specializing in renewable energy documentation, leverages their ta…
- 0.318 · Technical writer · A bilingual technical writer named Josiah Ortiz turns intricate API specs into accessible, bilingual user gui…
- 0.317 · Technical writer · Pamela Turner, a senior technical writer with a humanities‑inflected knack for turning complex specifications…
- 0.316 · Technical writer · Carla Prusak, a technical writer at a fast-growing software startup, leverages meticulous organization and a …

Returned instead at ef_search=100 (not in the exact top 10):

- 0.334 · Technical writer · Cindy Franklin leverages her STEM background, mastery of DITA XML and MadCap Flare, and a fiercely competitiv…
- 0.329 · Word processor / typist · Bryn Morris is a highly efficient remote typist who leverages advanced Word macros, meticulous proofreading, …
- 0.324 · Word processor / typist · Brandon Wiswedel, a meticulous word processor and budding technical writer, leverages 90‑wpm typing, macro au…
- 0.319 · Technical writer · Hyun Wu, a senior technical writer with 12 years of experience, transforms dense API specs into clear DITA‑ba…
- 0.319 · Technical writer · Naomi Majer, a meticulous technical writer specializing in renewable energy documentation, leverages their ta…
- 0.318 · Technical writer · A bilingual technical writer named Josiah Ortiz turns intricate API specs into accessible, bilingual user gui…

## 3. "UX researcher who runs usability studies"

| # | Similarity | ef=40 | ef=100 | Field | Bio |
|---|---|---|---|---|---|
| 1 | 0.662 | ✓ | ✓ | Web / digital interface designer | Dwight Moore, a 54-year-old senior UX strategist in Indianapolis, blends rigorous STEM-backed analytics with … |
| 2 | 0.653 | ✓ | ✓ | Web / digital interface designer | Raquel Salinas, a senior UX designer in the Greater Columbus area, leverages deep user‑centered research, ins… |
| 3 | 0.651 | ✓ | ✓ | Web / digital interface designer | Jessica Teems, a 44-year-old UI/UX specialist, blends a meticulous, analytical mindset with a strong visual s… |
| 4 | 0.647 | ✓ | ✓ | Web / digital interface designer | Kyree Farrar, a 34‑year‑old UX strategist with a reputation for marrying meticulous research with pragmatic d… |
| 5 | 0.645 | ✓ | ✓ | Web / digital interface designer | Sherri Mayes, a seasoned UX designer and front‑end developer known for meticulous accessibility audits and a … |
| 6 | 0.643 | ✓ | ✓ | Web / digital interface designer | Brandan Leavitt, a 51‑year‑old senior UX strategist and visionary design leader, pioneers immersive digital i… |
| 7 | 0.640 | ✓ | ✓ | Web / digital interface designer | Kimberly Jarvis, a 36‑year‑old senior UX designer in Chicago, blends rigorous user research with a playful, i… |
| 8 | 0.637 | ✓ | ✓ | Web / digital interface designer | Kayla Matos translates three decades of UX research, design system mastery and front‑end fluency into strateg… |
| 9 | 0.636 | ✓ | ✓ | Web / digital interface designer | Joseph Ally, a seasoned web and digital interface designer with over three decades of experience, leverages t… |
| 10 | 0.635 | ✓ | ✓ | Web / digital interface designer | Raymond Smith, a seasoned web and digital interface designer, blends his curiosity‑driven experimentation wit… |

## 4. "climate change, GIS and environmental fieldwork"

| # | Similarity | ef=40 | ef=100 | Field | Bio |
|---|---|---|---|---|---|
| 1 | 0.654 | ✓ | ✓ | Not in workforce | Madison Ghosal, a budding environmental analyst, combines rigorous GIS mapping and statistical research with … |
| 2 | 0.653 | ✓ | ✓ | Environmental science / geoscience technician | Damien Callaway, a 32‑year‑old environmental technician, leverages meticulous GIS expertise, rigorous water‑q… |
| 3 | 0.652 | ✓ | ✓ | Natural sciences manager | Jessica Menon, a senior environmental policy strategist who blends rigorous GIS analysis, interdisciplinary r… |
| 4 | 0.649 | ✓ | ✓ | Not in workforce | An emerging environmental analyst, Marirose Ruhland translates community-sourced water-quality data and GIS t… |
| 5 | 0.647 | ✓ | ✓ | Environmental science / geoscience technician | Nelson Aguilar, a 46‑year‑old environmental science technician turned senior consultant, blends rigorous fiel… |
| 6 | 0.646 | ✓ | ✓ | Environmental science / geoscience technician | Daniel Arosemena, a field-focused environmental geoscientist, leverages advanced GIS and remote sensing to de… |
| 7 | 0.640 | ✓ | ✓ | Environmental scientist / specialist including health | Christopher Woodruff, a seasoned environmental scientist in his mid‑forties, leverages his formidable GIS, st… |
| 8 | 0.638 | ✓ | ✓ | Environmental scientist / specialist including health | Nila Shelest, a senior environmental scientist with a mastery of GIS, statistical modeling, and interdiscipli… |
| 9 | 0.632 | ✓ | ✓ | Environmental scientist / specialist including health | Tracy Parker, a 32‑year‑old environmental scientist, blends rigorous GIS‑based spatial modeling and Python‑dr… |
| 10 | 0.625 | ✓ | ✓ | Environmental engineer | Que Olude, a senior environmental engineer who blends rigorous GIS‑based impact assessments with the wisdom o… |

## 5. "startup founder looking for a technical co-founder"

| # | Similarity | ef=40 | ef=100 | Field | Bio |
|---|---|---|---|---|---|
| 1 | 0.597 | ✗ | ✗ | Chief executive | Percy Scott, a 20‑year‑old tech startup founder in Omaha, blends rapid idea generation and data‑driven market… |
| 2 | 0.590 | ✗ | ✗ | Chief executive | Cleveland Macon is a tech startup founder who leverages a solid STEM foundation, data‑driven strategy, and a … |
| 3 | 0.534 | ✗ | ✗ | Chief executive | Jeron Dawson, a 21‑year‑old technology entrepreneur studying at SUNY Binghamton, merges data‑driven decision … |
| 4 | 0.531 | ✗ | ✗ | Chief executive | Cleatus Derbigny, a 23-year-old tech startup founder, blends meticulous financial modeling, corporate governa… |
| 5 | 0.528 | ✗ | ✗ | Chief executive | Michael Quimby is a 26‑year‑old startup co‑founder who blends a liberal‑arts perspective with razor‑sharp bus… |
| 6 | 0.519 | ✗ | ✗ | Chief executive | Bryan Nix is a tech-startup founder and CEO who steers his sustainable-technology company with data-driven st… |
| 7 | 0.511 | ✗ | ✗ | Chief executive | Kevin Jackson is a 26-year-old strategic startup founder who blends a data-driven, skeptical mindset with cha… |
| 8 | 0.511 | ✗ | ✗ | Chief executive | Terry Prasad, a 33‑year‑old founder‑CEO of a fast‑growing creative‑tech startup, merges visionary product dev… |
| 9 | 0.511 | ✗ | ✗ | Chief executive | Michael Desalle, a 26-year-old startup founder focused on e-commerce and business development, leverages data… |
| 10 | 0.508 | ✗ | ✗ | Chief executive | Jason Davis, a 19-year-old founder of a sustainable tech startup, blends pragmatic problem-solving with a cur… |

Returned instead at ef_search=40 (not in the exact top 10):

- 0.420 · No occupation · Keith Rollins is a 45‑year‑old aspiring handyman‑entrepreneur who combines woodworking, vintage‑truck repair,…
- 0.416 · No occupation · Benjamin Johnson, a 19‑year‑old hands‑on communicator, blends his knack for customer service and public speak…
- 0.407 · No occupation · Ralph Keith, a 39-year-old aspiring business graduate with a solid hands-on mechanical background, merges met…
- 0.404 · No occupation · Stephen Harrison, a 45‑year‑old handyman‑entrepreneur, leverages his hands‑on expertise in automotive repair,…
- 0.403 · Not in workforce · Brandon Trejo, a home-based DIY consultancy founder, leverages his practical mechanical, woodworking, and acc…
- 0.401 · Not in workforce · A pragmatic 45‑year‑old handyman‑entrepreneur named Daniel Johnson leverages their hands‑on expertise in smal…
- 0.398 · No occupation · Patrick Stevens is a budding PC refurbisher and aspiring electrician-apprentice, leveraging his hands-on tech…
- 0.395 · Not in workforce · Jamir Joseph, a 19‑year‑old aspiring mobile automotive service founder, leverages his meticulous planning, ha…
- 0.395 · No occupation · Donald Roark is a 41-year-old aspiring freelance handyman who blends their automotive technology background, …
- 0.395 · No occupation · Stephen Roesel, a 32‑year‑old aspiring HVAC and commercial refrigeration specialist, blends his hands‑on mech…

Returned instead at ef_search=100 (not in the exact top 10):

- 0.420 · No occupation · Keith Rollins is a 45‑year‑old aspiring handyman‑entrepreneur who combines woodworking, vintage‑truck repair,…
- 0.416 · No occupation · Benjamin Johnson, a 19‑year‑old hands‑on communicator, blends his knack for customer service and public speak…
- 0.407 · No occupation · Ralph Keith, a 39-year-old aspiring business graduate with a solid hands-on mechanical background, merges met…
- 0.405 · Computer support specialist · Christopher Pitts is a seasoned technical support specialist who blends two decades of hands‑on troubleshooti…
- 0.404 · No occupation · Stephen Harrison, a 45‑year‑old handyman‑entrepreneur, leverages his hands‑on expertise in automotive repair,…
- 0.403 · Not in workforce · Brandon Trejo, a home-based DIY consultancy founder, leverages his practical mechanical, woodworking, and acc…
- 0.401 · Not in workforce · A pragmatic 45‑year‑old handyman‑entrepreneur named Daniel Johnson leverages their hands‑on expertise in smal…
- 0.398 · No occupation · Patrick Stevens is a budding PC refurbisher and aspiring electrician-apprentice, leveraging his hands-on tech…
- 0.397 · No occupation · John Wetherington, a 28-year-old aspiring remote technical support specialist, blends self-taught troubleshoo…
- 0.396 · Computer support specialist · Thomas White, a 54-year-old veteran technical support specialist, leverages his 25-year mastery of hardware t…

## Summary

| Query | ef_search | Recall@10 | 10th exact similarity | Best replacement similarity |
|---|---|---|---|---|
| 1 | 40 | 0.3 | 0.587 | 0.584 |
| 1 | 100 | 0.3 | 0.587 | 0.584 |
| 2 | 40 | 0.4 | 0.334 | 0.334 |
| 2 | 100 | 0.4 | 0.334 | 0.334 |
| 3 | 40 | 1.0 | 0.635 | - |
| 3 | 100 | 1.0 | 0.635 | - |
| 4 | 40 | 1.0 | 0.625 | - |
| 4 | 100 | 1.0 | 0.625 | - |
| 5 | 40 | 0.0 | 0.508 | 0.420 |
| 5 | 100 | 0.0 | 0.508 | 0.420 |
