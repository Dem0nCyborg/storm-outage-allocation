import { test } from "node:test";
import assert from "node:assert/strict";
import { numbersIn, unsupportedNumbers } from "./numbers.ts";

test("reads numbers with thousands separators and decimals", () => {
  assert.deepEqual(numbersIn("1,234 customers, 4.3% and 12 h"), [1234, 4.3, 12]);
});

test("accepts numbers from the context and their roundings, rejects new ones", () => {
  const ctx = "Actual peak 23.7% of 28,329 customers; our median 5.83%";
  assert.deepEqual(unsupportedNumbers("Peak 23.7% (about 24%) of 28,329; median 5.8%.", ctx), []);
  assert.deepEqual(unsupportedNumbers("Roughly 6,700 people lost power.", ctx), [6700]);
  assert.deepEqual(unsupportedNumbers("Two or 3 counties.", ctx), []);
});
