/**
 * Assertion vocabulary shared by the note, the findings list, the collection, the
 * exports and disease ranking. The word lists mirror phentrieve/assertion_vocab.py,
 * so 'absent' -- and 'normal', a normalcy verdict that is a ruled-out abnormality --
 * exports as excluded: true, not only a literal 'negated'. Unlike the backend, an
 * unrecognized word fails closed to 'unknown': it is never read as present.
 */
const EXCLUDED_ASSERTIONS = new Set([
  'negated',
  'negative',
  'absent',
  'excluded',
  'no',
  'denied',
  'normal',
]);
const UNCERTAIN_ASSERTIONS = new Set(['uncertain', 'possible', 'suspected', 'probable']);
// A collection entry without a status was collected as present.
const AFFIRMED_ASSERTIONS = new Set(['', 'affirmed', 'present', 'yes', 'positive', 'confirmed']);

const canonical = (status) =>
  String(status ?? '')
    .trim()
    .toLowerCase();

export const isExcluded = (status) => EXCLUDED_ASSERTIONS.has(canonical(status));
// A hedged finding is neither observed nor excluded, so it is left out of the
// Phenopacket (#399).
export const isUncertain = (status) => UNCERTAIN_ASSERTIONS.has(canonical(status));
export const isAffirmed = (status) => AFFIRMED_ASSERTIONS.has(canonical(status));

/** Map any assertion word onto affirmed / negated / uncertain / unknown. */
export function normalizeAssertionStatus(status) {
  if (isExcluded(status)) return 'negated';
  if (isUncertain(status)) return 'uncertain';
  if (isAffirmed(status)) return 'affirmed';
  return 'unknown';
}

/**
 * Status of a finding in an API response. The API's own `excluded` flag wins, and
 * a finding without any status stays 'unknown' instead of counting as present.
 */
export function normalizeFindingStatus(status, excluded = false) {
  if (excluded === true) return 'negated';
  if (canonical(status) === '') return 'unknown';
  return normalizeAssertionStatus(status);
}

/** 'current' / 'historical', or null when the backend did not tell. */
export function normalizeTemporality(temporality) {
  const value = canonical(temporality);
  return value === 'current' || value === 'historical' ? value : null;
}

/**
 * Label of the person a query is about, or null if that is the patient or the backend did
 * not tell. A word that is not known here is not taken for the patient.
 */
export function otherPersonLabelKey(experiencer) {
  switch (canonical(experiencer)) {
    case '':
    case 'proband':
      return null;
    case 'family_history':
      return 'queryInterface.fullTextReceipt.familyFindings';
    case 'other':
      return 'queryInterface.fullTextReceipt.otherFindings';
    default:
      return 'resultsDisplay.personUnclear';
  }
}

const REPORT_PRIORITY = new Map([
  ['affirmed', 0],
  ['negated', 1],
  ['uncertain', 2],
  ['unknown', 3],
]);

function reportRank({ status, temporality }) {
  return REPORT_PRIORITY.get(status) * 2 + (temporality === 'historical' ? 1 : 0);
}

/**
 * One HPO term can be reported several times with different assertions ("no seizures
 * now", "febrile seizures in infancy"). It becomes one feature by the export rule of
 * phentrieve/phenopackets/utils.py (#399): observed wins over excluded, excluded over
 * hedged, non-historical over historical. The reports that disagree are returned with
 * it, so a negation is never dropped without a trace.
 *
 * @param {Array<{status: string, temporality?: string|null}>} reports - Normalized
 *   statuses, in first-seen order (the first one wins a tie).
 * @returns {{index: number, alsoReported: Array<{status: string, temporality: string|null}>}}
 */
export function selectReport(reports) {
  let index = 0;
  reports.forEach((report, i) => {
    if (reportRank(report) < reportRank(reports.at(index))) index = i;
  });
  return { index, alsoReported: disagreeingReports(reports.at(index).status, reports) };
}

/** Distinct reports whose status differs from the given one. */
export function disagreeingReports(status, reports) {
  const seen = new Set();
  return reports
    .filter((report) => {
      const key = `${report.status}|${report.temporality ?? ''}`;
      if (report.status === status || seen.has(key)) return false;
      seen.add(key);
      return true;
    })
    .map((report) => ({ status: report.status, temporality: report.temporality ?? null }));
}

/** All reports behind a finding or a collected phenotype, the leading one first. */
export function reportsOf(entry) {
  return [
    {
      status: normalizeAssertionStatus(entry?.assertion_status),
      temporality: normalizeTemporality(entry?.temporality),
    },
    ...(Array.isArray(entry?.also_reported) ? entry.also_reported : []),
  ];
}

/**
 * Whether a collected entry already carries everything a finding reports. Against a status
 * that the user set by hand, only another one set by hand has something to add.
 */
export function coversReports(entry, finding) {
  if (!entry) return false;
  if (entry.assertion_set_by_user && !finding.assertion_set_by_user) return true;
  const known = new Set(reportsOf(entry).map((report) => report.status));
  return reportsOf(finding).every((report) => known.has(report.status));
}

/**
 * Merge another report of an already collected term into its entry. Only the two leading
 * reports compete: what `also_reported` holds has already lost, maybe to the user. A status
 * set by hand wins (the collected one, if both are), then observed over excluded. All
 * reports that disagree with the result stay visible in `also_reported`.
 */
export function mergeReports(entry, incoming) {
  const [mine, ...mineToo] = reportsOf(entry);
  const [theirs, ...theirsToo] = reportsOf(incoming);
  const byUser = Boolean(entry.assertion_set_by_user);
  const theirsByUser = Boolean(incoming.assertion_set_by_user);
  const ranked = !byUser || mine.status === theirs.status;
  const incomingLeads =
    byUser === theirsByUser ? ranked && selectReport([mine, theirs]).index === 1 : theirsByUser;
  const lead = incomingLeads ? theirs : mine;
  if (incomingLeads) entry.assertion_status = lead.status;
  if (theirsByUser) entry.assertion_set_by_user = true;
  const isCurrent = [mine, theirs].some(
    (report) => report.status === lead.status && report.temporality === 'current'
  );
  const temporality = isCurrent ? 'current' : lead.temporality;
  if (temporality || incomingLeads) entry.temporality = temporality;

  const alsoReported = disagreeingReports(lead.status, [mine, theirs, ...mineToo, ...theirsToo]);
  if (alsoReported.length > 0) entry.also_reported = alsoReported;
}
