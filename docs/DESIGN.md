# Design

## Why this problem
Most MLOps projects train on a fixed file, so their monitoring has nothing to monitor. Here new data arrives every half hour, the true answer arrives a day later, and a professional forecast of the same quantity is public. Success can't be faked for long.

## Decisions

**Predict a correction, not the demand itself.** Trees can't output a value beyond what they saw in training. Starting from last week's demand, or from the operator's forecast, means the model only has to learn the difference.

**Weather as it was forecast, not as it turned out.** Training on measured weather would make the backtest look better than real life. The archive used here holds the forecast made two days before each hour, so everything was available before the deadline.

**One deadline, in London time.** Nothing after 08:00 on the day of issue may reach a feature. A test overwrites everything after it and checks that no feature changes.

**A challenger must earn its place.** Retraining starts for one of three reasons: the model is four weeks old, this week's errors are 30% above what was promised, or an input has shifted. The new model and the current one then forecast the same four weeks. If the new one is worse it is recorded and thrown away.

**The registry is a folder in Git.** Git already gives history, review and rollback, and the project makes a few models a month. MLflow would add a server and a database to look after. With several people training models, that would change.

**Forecasts are made ahead and served as files.** The API never runs a model during a request, so it stays fast and it works when training is broken. The cost is that a forecast can't react to news after 09:00.

**Drift is compared with the same season.** Compared with the whole year, winter would raise an alarm every December.

## What broke

**It "beat" the operator by 43%.** The first run said the operator missed by 2,405 MW, about 7%. That was too good to believe. The operator's *transmission* forecast leaves out exports and power used to pump water uphill at night, but the measurement I compared it with includes both. At 5am the gap was about 4,000 MW, every day. Comparing *national* demand on both sides brought the operator to 3.1% and my lead down to 5%.

**The operator's summer forecasts were missing.** I asked for its forecast at 09:00 UTC. In summer that is 10:00 in London, when a newer publication has replaced the one for tomorrow. Two thirds of the test days had silently disappeared. The data was fine and my clock was wrong.

**The 80% range held only half the answers.** Tree models fit their own past too closely, so their idea of a normal error was too small. The last 60 days are now kept back to measure how much wider the range must be. It then held 83% over the backtest.

**Impossible values stopped everything.** The operator published 0 MW for several half hours before Christmas. The first version refused to forecast at all. It now drops those values, says so on the dashboard, and carries on without them.

## Next
- A year of live results, which is the only test that counts.
- Weather from the whole country, weighted by how each region's demand responds to it.
