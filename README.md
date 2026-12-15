# tft-placement-predictor

Predicts Teamfight Tactics placements from end-of-game boards using ranked match data from the Riot API.

## How it works

The crawler starts from challenger and grandmaster players and downloads their recent ranked matches. Requests run in parallel on a thread pool and share one rate limiter so the crawler stays under Riot's API limits. Each match is saved to SQLite as soon as it arrives, so a stopped crawl picks up where it left off.

Each match is split into 8 boards, one per player, with their units, star levels, items, traits and augments. Fields that give away the placement, like the round a player was eliminated, are dropped.

A gradient-boosted model is trained on older patches and tested on the newest one. For evaluation, the 8 boards in each lobby are ranked by predicted placement and compared with the real result, and the model is compared against simple baselines such as ranking players by level.
