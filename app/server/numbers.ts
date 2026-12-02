// Number check for language-model answers: every number in the answer must already appear in the
// context the model was given (the explanation's facts and text, the background, the question),
// allowing only the roundings of those numbers. Small counts (0-10) are always allowed.

const NUM = /\d[\d,]*(?:\.\d+)?/g;

export function numbersIn(text: string): number[] {
  return (text.match(NUM) ?? []).map((s) => Number(s.replace(/,/g, ""))).filter((n) => Number.isFinite(n));
}

export function unsupportedNumbers(answer: string, context: string): number[] {
  const allowed = numbersIn(context);
  const ok = (n: number) =>
    (Number.isInteger(n) && n <= 10) ||
    allowed.some((a) => a === n || Math.round(a) === n || Math.round(a * 10) / 10 === n || Math.round(a * 100) / 100 === n);
  return [...new Set(numbersIn(answer).filter((n) => !ok(n)))];
}
