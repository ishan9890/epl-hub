// Best-effort club colours: a primary kit colour and an alternate used on a clash.
// They are tuned for the site's dark background, so navy and black kits use the club's
// white instead (Spurs, Newcastle, Fulham) and deep blues are lifted until they read clearly.
// Keys must match the team names in your data (football-data spelling).
const TEAMS = {
  "Arsenal":       { code: "ARS", color: "#F0252F", alt: "#E9CF8A" },
  "Aston Villa":   { code: "AVL", color: "#B23A66", alt: "#95BFE5" },
  "Bournemouth":   { code: "BOU", color: "#E62333", alt: "#F2F2EE" },
  "Brentford":     { code: "BRE", color: "#F23540", alt: "#F2B400" },
  "Brighton":      { code: "BHA", color: "#2F86F0", alt: "#F2D000" },
  "Chelsea":       { code: "CHE", color: "#3D6BFF", alt: "#F0C23C" },
  "Coventry":      { code: "COV", color: "#59CBE8", alt: "#F2F2EE" },
  "Crystal Palace":{ code: "CRY", color: "#4A78D8", alt: "#E8455A" },
  "Everton":       { code: "EVE", color: "#3F68F5", alt: "#E8C100" },
  "Fulham":        { code: "FUL", color: "#F2F2EE", alt: "#E8354A" },
  "Hull":          { code: "HUL", color: "#F59A1C", alt: "#F2F2EE" },
  "Ipswich":       { code: "IPS", color: "#4A82E8", alt: "#F2A900" },
  "Leeds":         { code: "LEE", color: "#F4F4F0", alt: "#FFCD00" },
  "Liverpool":     { code: "LIV", color: "#E0213A", alt: "#00B8A8" },
  "Man City":      { code: "MCI", color: "#6CABDD", alt: "#F2F2EE" },
  "Man United":    { code: "MUN", color: "#E8352A", alt: "#F2F2EE" },
  "Newcastle":     { code: "NEW", color: "#F2F2EE", alt: "#41B6E6" },
  "Nott'm Forest": { code: "NFO", color: "#EE1C25", alt: "#F2F2EE" },
  "Sunderland":    { code: "SUN", color: "#F0303A", alt: "#F2F2EE" },
  "Tottenham":     { code: "TOT", color: "#F2F2EE", alt: "#8FA3E8" },
};

const FALLBACK = { color: "#9DBDB6", alt: "#E9F5EC" };
const CLASH = 100;   // colours closer than this count as a clash (tweak by eye)
const warned = new Set();

export function teamInfo(name) {
  const known = TEAMS[name];
  if (known) return known;
  if (!warned.has(name)) {
    warned.add(name);
    console.warn(`No colours for "${name}" in teams.js; using a neutral grey.`);
  }
  return { code: name.slice(0, 3).toUpperCase(), ...FALLBACK };
}

function rgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
}

// "Redmean" colour difference: a cheap formula that tracks how different two colours look.
function distance(hexA, hexB) {
  const a = rgb(hexA);
  const b = rgb(hexB);
  const rmean = (a.r + b.r) / 2;
  const dr = a.r - b.r;
  const dg = a.g - b.g;
  const db = a.b - b.b;
  return Math.sqrt(
    (2 + rmean / 256) * dr * dr + 4 * dg * dg + (2 + (255 - rmean) / 256) * db * db
  );
}

// Home keeps its colour. Away switches to its alternate only if that avoids a clash.
export function kitColours(homeName, awayName) {
  const home = teamInfo(homeName);
  const away = teamInfo(awayName);

  const primary = distance(home.color, away.color);
  if (primary >= CLASH) return { home: home.color, away: away.color, clash: false };

  const alternate = distance(home.color, away.alt);
  return alternate > primary
    ? { home: home.color, away: away.alt, clash: true }
    : { home: home.color, away: away.color, clash: true };
}

const INK = "#071F22";     // --deep in style.css

// How bright a colour looks (0 = black, 1 = white), using the standard WCAG formula.
function luminance(hex) {
  const n = parseInt(hex.slice(1), 16);
  const channel = (v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * channel((n >> 16) & 255) + 0.7152 * channel((n >> 8) & 255) + 0.0722 * channel(n & 255);
}

// Choose white or dark text, whichever is easier to read on this background.
export function textOn(hex) {
  const L = luminance(hex);
  const againstWhite = 1.05 / (L + 0.05);
  const againstInk = (L + 0.05) / (luminance(INK) + 0.05);
  return againstWhite >= againstInk ? "#FFFFFF" : INK;
}

const PAGE = "#0B2B2C";      // --turf in style.css
const CHALK = "#E9F5EC";
const LINE_CONTRAST = 3;     // WCAG minimum for a graphic against its background

// A club colour light enough to read as a thin line on the page; deep kits are mixed towards chalk.
export function lineColour(hex) {
  const from = rgb(hex);
  const chalk = rgb(CHALK);
  const mix = (a, b, t) => Math.round(a + (b - a) * t).toString(16).padStart(2, "0");
  for (let t = 0; t < 1; t += 0.05) {
    const colour = `#${mix(from.r, chalk.r, t)}${mix(from.g, chalk.g, t)}${mix(from.b, chalk.b, t)}`;
    if ((luminance(colour) + 0.05) / (luminance(PAGE) + 0.05) >= LINE_CONTRAST) return colour;
  }
  return CHALK;
}
