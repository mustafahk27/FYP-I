import raw from "./data/results.json";
import type { Results } from "./types";

export const results = raw as unknown as Results;
