const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const compact = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });
const plural = new Intl.PluralRules("en-US");

export const int = (v: number) => nf0.format(Math.round(v));
export const one = (v: number) => nf1.format(v);
export const short = (v: number) => compact.format(v);
export const pct = (frac: number) => {
  const p = frac * 100;
  if (p === 0) return "0%";
  if (p < 0.1) return "<0.1%";
  return `${p < 10 ? p.toFixed(1) : p.toFixed(0)}%`;
};
export const count = (n: number, one: string, many = `${one}s`) =>
  `${int(n)} ${plural.select(n) === "one" ? one : many}`;

const TZ = "America/New_York";
const dDate = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: TZ });
const dDay = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: TZ });
const dTime = new Intl.DateTimeFormat("en-US", {
  weekday: "short",
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
  timeZone: TZ,
  timeZoneName: "short",
});
export const date = (iso: string | Date) => dDate.format(new Date(iso));
export const day = (iso: string | Date) => dDay.format(new Date(iso));
export const dateTime = (d: Date) => dTime.format(d);
export function dateRange(a: string, b: string) {
  const s = day(a);
  const e = day(b);
  return s === e ? date(a) : `${s} – ${date(b)}`;
}

export const FAMILY_LABEL: Record<string, string> = {
  convective: "Thunderstorms",
  wind: "High wind",
  winter: "Winter",
  tropical: "Tropical",
  other: "Other",
};
