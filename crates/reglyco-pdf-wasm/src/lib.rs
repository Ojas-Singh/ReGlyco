//! Small, separately loaded PDF renderer for the versioned browser report.

use serde_json::Value;
use wasm_bindgen::prelude::*;

/// Text of a PDF string in WinAnsi (Latin-1 for what a report uses): ASCII as
/// it is, `°`, `Å`, `·`, `×` and `±` by their octal codes, the Greek angle
/// names spelled out, anything else `?`.
fn pdf_text(value: &str) -> String {
    let mut text = String::new();
    for character in value.chars() {
        match character {
            '\\' => text.push_str("\\\\"),
            '(' => text.push_str("\\("),
            ')' => text.push_str("\\)"),
            'φ' => text.push_str("phi"),
            'ψ' => text.push_str("psi"),
            '→' => text.push_str("->"),
            '–' | '—' | '−' => text.push('-'),
            '…' => text.push_str("..."),
            character if character.is_ascii_graphic() || character == ' ' => text.push(character),
            '°' | 'Å' | '·' | '×' | '±' => {
                text.push_str(&format!("\\{:03o}", character as u32))
            }
            _ => text.push('?'),
        }
    }
    text
}

fn field<'a>(value: &'a Value, path: &[&str]) -> &'a str {
    path.iter()
        .try_fold(value, |current, key| current.get(*key))
        .and_then(Value::as_str)
        .unwrap_or("")
}

fn at<'a>(value: &'a Value, path: &[&str]) -> &'a Value {
    path.iter()
        .try_fold(value, |current, key| current.get(*key))
        .unwrap_or(&Value::Null)
}

fn rows(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

/// `A:38` from any of the shapes a site takes in a report
/// (`{chain, residueNumber}`, `{chain, number}`, `{residue: {...}}`, `"A:38"`).
fn site_label(site: &Value) -> String {
    if let Some(text) = site.as_str() {
        return text
            .rsplitn(3, ':')
            .take(2)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(":");
    }
    let site = site
        .get("residue")
        .or_else(|| site.get("anchor"))
        .unwrap_or(site);
    let number = site
        .get("residueNumber")
        .or_else(|| site.get("residue_number"))
        .or_else(|| site.get("number"))
        .and_then(Value::as_i64);
    let insertion = site
        .get("insertionCode")
        .or_else(|| site.get("insertion_code"))
        .and_then(Value::as_str)
        .unwrap_or("");
    match (site.get("chain").and_then(Value::as_str), number) {
        (Some(chain), Some(number)) => format!("{chain}:{number}{insertion}"),
        _ => String::new(),
    }
}

fn plural(count: usize, noun: &str) -> String {
    format!("{count} {noun}{}", if count == 1 { "" } else { "s" })
}

/// What was made, in the words of the on-page report.
fn headline(bundle: &Value) -> String {
    let report = at(bundle, &["report"]);
    let sites = rows(at(report, &["sites"]));
    let built = sites
        .iter()
        .filter(|site| {
            site.get("glycanId")
                .and_then(Value::as_str)
                .is_some_and(|id| !id.trim().is_empty())
        })
        .count();
    let analysis = at(report, &["analysis"]);
    let repaired = rows(at(analysis, &["repack", "sites"]))
        .iter()
        .filter(|site| field(site, &["status"]) == "repaired")
        .count();
    if field(bundle, &["status"]) == "failed" {
        return field(report, &["title"]).into();
    }
    match field(bundle, &["workflow"]) {
        "uniprot" | "site_build" if repaired > 0 => {
            format!("{} built and repacked", plural(built, "glycan"))
        }
        "uniprot" | "site_build" => format!("{} built", plural(built, "glycan")),
        "ensemble" => {
            let frames = at(analysis, &["ensembleTorsion", "frames"])
                .as_u64()
                .or_else(|| at(analysis, &["frames"]).as_u64())
                .unwrap_or(0) as usize;
            format!("{} of {}", plural(frames, "frame"), plural(built, "glycan"))
        }
        "n_scan" => {
            let accessible = sites
                .iter()
                .filter(|site| matches!(field(site, &["status"]), "accessible" | "compatible"))
                .count();
            format!(
                "GlcNAc at {accessible} of {}",
                plural(sites.len(), "sequon")
            )
        }
        "relax" if !at(analysis, &["repack"]).is_null() => {
            format!("{} repaired", plural(repaired, "glycan"))
        }
        _ => field(report, &["title"]).into(),
    }
}

/// One line of the page: text at a column, in regular or bold.
struct Cell {
    x: f64,
    bold: bool,
    size: f64,
    text: String,
}

fn cell(x: f64, text: impl Into<String>) -> Cell {
    Cell {
        x,
        bold: false,
        size: 9.5,
        text: text.into(),
    }
}

fn bold(x: f64, text: impl Into<String>) -> Cell {
    Cell {
        x,
        bold: true,
        size: 9.5,
        text: text.into(),
    }
}

/// The report as lines of cells; `None` is a gap.
fn layout(bundle: &Value) -> Vec<Option<Vec<Cell>>> {
    let report = at(bundle, &["report"]);
    let analysis = at(report, &["analysis"]);
    let mut lines: Vec<Option<Vec<Cell>>> = Vec::new();
    lines.push(Some(vec![Cell {
        x: 54.0,
        bold: true,
        size: 18.0,
        text: headline(bundle),
    }]));
    let status = field(bundle, &["status"]);
    if status != "succeeded" && !status.is_empty() {
        lines.push(Some(vec![cell(
            54.0,
            format!("{status}: {}", field(report, &["summary"])),
        )]));
    }
    lines.push(None);

    // One row per site, as on the page: glycan, attachment angles, placement.
    let searched = rows(at(analysis, &["searchDiagnostics", "sites"]));
    let observed = rows(at(analysis, &["attachmentObservations"]));
    let repack = rows(at(analysis, &["repack", "sites"]));
    let sites = rows(at(report, &["sites"]));
    let scan = field(bundle, &["workflow"]) == "n_scan";
    if !sites.is_empty() {
        let mut header = vec![
            bold(54.0, "Site"),
            bold(120.0, if scan { "Accessibility" } else { "Glycan" }),
        ];
        if !scan {
            header.push(bold(215.0, "Attachment phi / psi"));
            header.push(bold(330.0, "Placement"));
        }
        lines.push(Some(header));
        for site in sites {
            let label = site_label(at(site, &["site"]));
            let mut row = vec![cell(54.0, label.clone())];
            if scan {
                row.push(cell(
                    120.0,
                    match field(site, &["status"]) {
                        "compatible" => "accessible",
                        "accessible" => "accessible alone",
                        "candidate" => "not assessed",
                        _ => "blocked",
                    },
                ));
                lines.push(Some(row));
                continue;
            }
            row.push(cell(120.0, field(site, &["glycanId"])));
            let search = searched
                .iter()
                .find(|entry| site_label(at(entry, &["site"])) == label);
            // The angles of the exported model where they were measured, else the search's.
            let angles = observed
                .iter()
                .rev()
                .find(|entry| site_label(at(entry, &["site"])) == label)
                .or(search);
            if let Some(angles) = angles
                && let (Some(phi), Some(psi)) = (
                    at(angles, &["phiDegrees"]).as_f64(),
                    at(angles, &["psiDegrees"]).as_f64(),
                )
            {
                row.push(cell(215.0, format!("{phi:.1}° / {psi:.1}°")));
            }
            let partners = search
                .map(|entry| {
                    rows(at(entry, &["clashPartners"]))
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let placement = match search.map(|entry| field(entry, &["status"])) {
                Some("clear") => "No clashes".to_string(),
                Some("unresolved") if !partners.is_empty() => {
                    format!("Clashes with {}", partners.join(", "))
                }
                Some("unresolved") => "No clash-free placement found".into(),
                Some(other) => other.to_string(),
                None => match field(site, &["status"]) {
                    "unresolved" => "No clash-free placement found".into(),
                    "missing" => "Not placed".into(),
                    _ => String::new(),
                },
            };
            row.push(cell(330.0, placement));
            lines.push(Some(row));
        }
        lines.push(None);
    }

    if !repack.is_empty() {
        lines.push(Some(vec![bold(54.0, "Repack")]));
        lines.push(Some(vec![
            bold(54.0, "Site"),
            bold(120.0, "Clash overlap (Å)"),
            bold(225.0, "Amide from planar"),
            bold(335.0, "N-C1 (Å)"),
            bold(425.0, "First sugar moved"),
        ]));
        for site in repack {
            let label = site_label(at(site, &["site", "anchor"]));
            if field(site, &["status"]) != "repaired" {
                lines.push(Some(vec![
                    cell(54.0, label),
                    cell(
                        120.0,
                        format!("kept its pose: {}", field(site, &["reason"])),
                    ),
                ]));
                continue;
            }
            let pair = |key: &str, digits: usize, unit: &str| {
                let before = at(site, &["before", key]).as_f64().unwrap_or(f64::NAN);
                let after = at(site, &["after", key]).as_f64().unwrap_or(f64::NAN);
                format!("{before:.digits$}{unit} → {after:.digits$}{unit}")
            };
            lines.push(Some(vec![
                cell(54.0, label),
                cell(120.0, pair("glycan_overlap", 2, "")),
                cell(225.0, pair("amide_deviation", 0, "°")),
                cell(335.0, pair("link_bond", 2, "")),
                cell(
                    425.0,
                    format!(
                        "{:.2} Å",
                        at(site, &["root_shift"]).as_f64().unwrap_or(f64::NAN)
                    ),
                ),
            ]));
        }
        lines.push(Some(vec![cell(54.0, "An overlap above 0.6 Å is a severe clash; an amide more than 15° from planar is twisted.")]));
        lines.push(None);
    }

    let warnings = rows(at(bundle, &["warnings"]));
    if !warnings.is_empty() {
        lines.push(Some(vec![bold(54.0, "Notes")]));
        for warning in warnings.iter().filter_map(Value::as_str).take(12) {
            lines.push(Some(vec![cell(
                54.0,
                warning.chars().take(110).collect::<String>(),
            )]));
        }
        lines.push(None);
    }

    lines.push(Some(vec![bold(54.0, "Run details")]));
    let mut detail = |label: &str, value: String| {
        if !value.is_empty() {
            lines.push(Some(vec![cell(54.0, label), cell(160.0, value)]));
        }
    };
    let budget = at(analysis, &["searchBudget"]);
    if let (Some(population), Some(generations)) = (
        at(budget, &["populationSize"]).as_u64(),
        at(budget, &["generations"]).as_u64(),
    ) {
        detail("Search budget", format!("{population} × {generations}"));
    }
    let seed = at(report, &["provenance", "method", "seed"]);
    let seed = if seed.is_null() {
        at(report, &["provenance", "request", "options", "seed"])
    } else {
        seed
    };
    // Only a search has a seed worth quoting.
    if matches!(
        field(bundle, &["workflow"]),
        "uniprot" | "site_build" | "ensemble"
    ) && let Some(seed) = seed.as_u64()
    {
        detail("Seed", seed.to_string());
    }
    detail("Engine", field(report, &["engineVersion"]).into());
    detail("Generated", field(report, &["generatedAt"]).into());
    detail("Input SHA-256", field(report, &["inputSha256"]).into());
    lines.push(None);
    lines.push(Some(vec![cell(54.0, "Made in the browser by ReGlyco (glycoshape.org). The ZIP holds the model, report.json and every angle.")]));
    lines
}

const PAGE_HEIGHT: f64 = 842.0;
const TOP: f64 = 780.0;
const BOTTOM: f64 = 60.0;
const LEADING: f64 = 16.0;

fn render(bundle: &Value) -> Vec<u8> {
    // Lay the lines out down the page; a new page when the next line would fall off.
    let mut pages: Vec<String> = vec![String::new()];
    let mut y = TOP;
    for line in layout(bundle) {
        let Some(cells) = line else {
            y -= LEADING * 0.6;
            continue;
        };
        let height = cells
            .iter()
            .map(|cell| cell.size)
            .fold(0.0, f64::max)
            .max(9.5)
            / 9.5
            * LEADING;
        if y - height < BOTTOM {
            pages.push(String::new());
            y = TOP;
        }
        let page = pages.last_mut().expect("at least one page");
        for cell in cells {
            page.push_str(&format!(
                "BT /F{} {} Tf {:.1} {:.1} Td ({}) Tj ET\n",
                if cell.bold { 2 } else { 1 },
                cell.size,
                cell.x,
                y,
                pdf_text(&cell.text)
            ));
        }
        y -= height;
    }
    // Objects: 1 catalog, 2 pages, 3 and 4 the two fonts, then a page and its stream for each page.
    let count = pages.len();
    let kids = (0..count)
        .map(|page| format!("{} 0 R", 5 + page * 2))
        .collect::<Vec<_>>()
        .join(" ");
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {count} >>"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    for (page, stream) in pages.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {PAGE_HEIGHT}] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {} 0 R >>",
            6 + page * 2
        ));
        objects.push(format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            stream.len(),
            stream
        ));
    }
    let mut output = String::from("%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (index, object) in objects.iter().enumerate() {
        offsets.push(output.len());
        output.push_str(&format!("{} 0 obj\n{}\nendobj\n", index + 1, object));
    }
    let xref = output.len();
    output.push_str(&format!(
        "xref\n0 {}\n0000000000 65535 f \n",
        objects.len() + 1
    ));
    for offset in offsets {
        output.push_str(&format!("{offset:010} 00000 n \n"));
    }
    output.push_str(&format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    ));
    output.into_bytes()
}

#[wasm_bindgen]
pub fn render_pdf(bundle: JsValue) -> Result<js_sys::Uint8Array, JsValue> {
    let bundle: Value = serde_wasm_bindgen::from_value(bundle)
        .map_err(|error| JsValue::from_str(&format!("invalid report bundle: {error}")))?;
    Ok(js_sys::Uint8Array::from(render(&bundle).as_slice()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(bytes: &[u8]) -> String {
        String::from_utf8(bytes.to_vec()).expect("the renderer writes ASCII")
    }

    #[test]
    fn renders_a_pdf_from_an_in_memory_report() {
        let bytes = render(
            &serde_json::json!({ "workflow": "validate", "status": "succeeded", "report": { "title": "ReGlyco", "summary": "Valid", "engineVersion": "1", "generatedAt": "now", "inputSha256": "abc" } }),
        );
        assert!(bytes.starts_with(b"%PDF-1.4"));
        assert!(bytes.ends_with(b"%%EOF\n"));
        assert!(text(&bytes).contains("(ReGlyco)"));
    }

    #[test]
    fn a_build_is_one_row_per_site_without_the_search_telemetry() {
        let pdf = text(&render(&serde_json::json!({
            "workflow": "uniprot", "status": "succeeded",
            "report": {
                "title": "UniProt one-shot glycosylation", "summary": "Workflow completed successfully.",
                "engineVersion": "0.2.8", "generatedAt": "2026-12-09", "inputSha256": "abc",
                "sites": [
                    { "site": { "model": 1, "chain": "A", "residueNumber": 38 }, "glycanId": "G00028MO", "status": "built" },
                    { "site": { "model": 1, "chain": "A", "residueNumber": 75 }, "glycanId": "G00028MO", "status": "built" }
                ],
                "analysis": {
                    "searchBudget": { "populationSize": 128, "generations": 100 },
                    "searchDiagnostics": { "firstFeasibleScore": 5.5, "sites": [
                        { "site": { "residue": { "chain": "A", "number": 38, "insertion_code": null } }, "status": "clear", "phiDegrees": -95.1, "psiDegrees": 179.4, "clashPartners": [] },
                        { "site": { "residue": { "chain": "A", "number": 75, "insertion_code": null } }, "status": "unresolved", "phiDegrees": -87.6, "psiDegrees": 179.4, "clashPartners": ["A:77"] }
                    ] }
                },
                "provenance": { "method": { "seed": 7 } }
            }
        })));
        assert!(pdf.contains("(2 glycans built)"));
        assert!(pdf.contains("(A:38)") && pdf.contains("(No clashes)"));
        assert!(pdf.contains("(-95.1\\260 / 179.4\\260)"));
        assert!(pdf.contains("(Clashes with A:77)"));
        assert!(pdf.contains("(128 \\327 100)") && pdf.contains("(Seed)"));
        assert!(!pdf.contains("Workflow completed successfully"));
        assert!(!pdf.contains("5.5"));
    }

    #[test]
    fn a_repack_lists_what_was_wrong_and_is_right_now() {
        let pdf = text(&render(&serde_json::json!({
            "workflow": "relax", "status": "succeeded",
            "report": { "title": "Glycoprotein relaxation", "summary": "", "engineVersion": "0.2.8", "generatedAt": "now", "inputSha256": "abc", "sites": [],
                "analysis": { "repack": { "sites": [
                    { "site": { "anchor": { "chain": "A", "number": 166, "insertion_code": null }, "glycan": [] }, "status": "repaired",
                      "before": { "glycan_overlap": 0.49, "amide_deviation": 21.9, "link_bond": 1.338 },
                      "after": { "glycan_overlap": 0.17, "amide_deviation": 4.1, "link_bond": 1.431 }, "root_shift": 0.138 },
                    { "site": { "anchor": { "chain": "B", "number": 12, "insertion_code": null }, "glycan": [] }, "status": "kept", "reason": "the asparagine has no neighbouring residue in its chain" }
                ] } } }
        })));
        assert!(pdf.contains("(1 glycan repaired)"));
        assert!(
            pdf.contains("(0.49 -> 0.17)")
                && pdf.contains("(22\\260 -> 4\\260)")
                && pdf.contains("(1.34 -> 1.43)")
        );
        assert!(pdf.contains("(0.14 \\305)"));
        assert!(pdf.contains("kept its pose: the asparagine has no neighbouring residue"));
        assert!(!pdf.contains("(Seed)"));
    }

    #[test]
    fn many_sites_run_onto_further_pages() {
        let sites = (1..=120)
            .map(|number| serde_json::json!({ "site": { "chain": "A", "residueNumber": number }, "glycanId": "G00028MO", "status": "built" }))
            .collect::<Vec<_>>();
        let pdf = text(&render(
            &serde_json::json!({ "workflow": "site_build", "status": "succeeded", "report": { "title": "", "sites": sites, "analysis": {} } }),
        ));
        assert!(pdf.contains("/Count 3"));
        assert!(pdf.contains("(A:120)"));
    }
}
