export function normalizeIdentifierCandidate(value) {
  return String(value ?? '')
    .replace(/[\s.-]/gu, '')
    .toUpperCase();
}

export function validateSpanishDniNie(value) {
  const normalized = normalizeIdentifierCandidate(value);
  const match = /^(?:(\d{8})|([XYZ])(\d{7}))([A-Z])$/u.exec(normalized);
  if (!match) return false;

  const checksumLetters = 'TRWAGMYFPDXBNJZSQVHLCKE';
  const prefixMap = { X: '0', Y: '1', Z: '2' };
  const number = match[1] ?? `${prefixMap[match[2]]}${match[3]}`;
  const expected = checksumLetters[Number(number) % 23];
  return match[4] === expected;
}

export function validateDutchBsn(value) {
  const normalized = normalizeIdentifierCandidate(value);
  if (!/^\d{9}$/u.test(normalized)) return false;

  const digits = [...normalized].map(Number);
  const checksum =
    digits[0] * 9 +
    digits[1] * 8 +
    digits[2] * 7 +
    digits[3] * 6 +
    digits[4] * 5 +
    digits[5] * 4 +
    digits[6] * 3 +
    digits[7] * 2 -
    digits[8];
  return checksum % 11 === 0;
}

export function validateGermanKvnr(value) {
  return /^[A-Z]\d{9}$/u.test(normalizeIdentifierCandidate(value));
}

export function validateFrenchNir(value) {
  const normalized = normalizeIdentifierCandidate(value);
  const isValidLength = normalized.length === 13 || normalized.length === 15;
  if (!isValidLength || (normalized[0] !== '1' && normalized[0] !== '2')) return false;
  // Support Corsica department codes 2A/2B at positions 5-6 in addition to digits
  const numericBody =
    normalized.slice(0, 5) + normalized.slice(5, 7).replace(/2[AB]/u, '20') + normalized.slice(7);
  if (!/^\d+$/u.test(numericBody)) {
    return false;
  }
  const month = Number(normalized.slice(3, 5));
  return (month >= 1 && month <= 12) || month === 62 || month === 63;
}

export const VALIDATORS = Object.freeze({
  validateSpanishDniNie,
  validateDutchBsn,
  validateGermanKvnr,
  validateFrenchNir,
});
