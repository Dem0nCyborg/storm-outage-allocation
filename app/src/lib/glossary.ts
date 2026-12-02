// Plain-language definitions for the terms the app uses. Every number here comes from the
// project's results (Phase 3 calibration, config/decision.yaml, Phase 7); nothing is generated at
// runtime. Terms appear with a dotted underline; clicking one opens its definition.

export interface Term {
  term: string;
  body: string[];
}

export const GLOSSARY: Record<string, Term> = {
  share_out: {
    term: "Share of customers out",
    body: [
      "The share of a county's electricity customers without power at a moment, from the US Department of Energy's EAGLE-I feed, reported every 15 minutes.",
      "A county's peak is the highest share during the storm. That peak is what the forecasts predict.",
    ],
  },
  range: {
    term: "Forecast range (5–95%)",
    body: [
      "Instead of one number, our forecast gives a range for each county's peak. We expect the actual peak to land inside the 5–95% range 9 times in 10, and inside the darker 25–75% band half the time. The tick is the median: as likely to be above it as below.",
      "Checked on the 2024 storms, the actual peak stayed under our 95th percentile 92.8% of the time (the aim is 95%), so the top of the range is slightly too low.",
    ],
  },
  median: {
    term: "Median",
    body: ["The middle of the forecast: the actual peak is as likely to come out above it as below it."],
  },
  lightgbm: {
    term: "LightGBM point forecast",
    body: [
      "LightGBM is a widely used machine-learning method (gradient-boosted decision trees). Here it is trained to give one number per county: its best single guess of the peak share out.",
      "This is the kind of forecast a standard plan rests on, so it is the main comparison for our range.",
    ],
  },
  population: {
    term: "Share of customers (no forecast)",
    body: [
      "Places crews in proportion to how many customers each county has, ignoring the storm. A simple baseline: any forecast should beat it.",
    ],
  },
  crews: {
    term: "Mutual-aid crews and the crew budget",
    body: [
      "Repair crews borrowed from other utilities and placed before a storm, on top of each county's own crews. Every plan gets the same number.",
      "1× is the number of crews our median forecast says the storm needs. ¼× means crews are scarce, 4× that they are plentiful.",
    ],
  },
  customer_hours: {
    term: "Customer-hours (modelled)",
    body: [
      "One customer without power for one hour. A county with 1,000 customers out for 10 hours loses 10,000 customer-hours.",
      "These are modelled, not observed: the actual outage size times a restoration time predicted from the crews each plan put there. More crews restore faster, with diminishing returns (an assumed crew effect, elasticity 0.6).",
    ],
  },
  hindsight: {
    term: "Hindsight plan",
    body: [
      "The best placement of the same crews if the actual outage had been known in advance. No real plan can do this; it is the yardstick.",
      "“+20% vs hindsight” means a plan lost 20% more customer-hours than this ideal. Lower is better.",
    ],
  },
  held_back: {
    term: "Holding crews back",
    body: [
      "Instead of placing every crew before the storm, a plan may keep some in reserve and send them once each county's peak is known.",
      "A late crew arrives behind the others, so it counts as half a crew placed in advance (an assumption, not a measurement). The plan also gets to see the true peaks before it sends them, which flatters it.",
    ],
  },
  wait_and_see: {
    term: "Hold every crew back",
    body: [
      "A rule with no forecast: keep every crew in reserve and send them all once the peaks are known. It shows how much of holding back's gain needs a forecast at all.",
    ],
  },
  peaks_in: {
    term: "All peaks in",
    body: [
      "The moment the last county of the storm reached its peak. In this replay, that is when held-back crews are sent.",
    ],
  },
  copula: {
    term: "Counties hit together (copula)",
    body: [
      "Neighbouring counties tend to be hit at the same time. A Gaussian copula, with links that weaken with distance, joins the county ranges into 1,000 realistic joint scenarios per storm. That gives the range for the whole storm.",
    ],
  },
  sum_of_peaks: {
    term: "Customers out at peak, summed",
    body: [
      "Each county's own peak, added up. Counties peak at different times, so this is larger than the most customers out at any single moment.",
    ],
  },
  test_year: {
    term: "Test year (held out)",
    body: [
      "Models were built and tuned on 2019–2023. 2024 was set aside and used for the final test, with every setting frozen first, so its results show how the method does on storms it never saw.",
    ],
  },
  modelled: {
    term: "Observed vs modelled",
    body: [
      "The outage on the map is observed data. The customer-hours under each plan are modelled: no crews were actually moved, so they come from a restoration model and assumptions.",
    ],
  },
};
