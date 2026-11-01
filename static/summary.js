/* Trip summary renderer — shared by the chat page (steps 3.6 / 3B.4) and
   the /trip/{id} report page (step 3.7). Pure view code: takes
   itinerary_json and paints the budget card, the structured day-by-day
   report, and the budget/day/category charts. No navigation links —
   the chat's left half IS the full report (UX rework 3B.4). */

const TS_COLORS = {
    flights: "#D9542B",
    hotels: "#0E7C7B",
    activities: "#E9A13B",
    transport: "#5B544C",
};
const TS_LABELS = {
    flights: "Flights",
    hotels: "Stays",
    activities: "Activities",
    transport: "Transport",
};

function escapeHtml(text) {
    return text
        .replace(/&/g, "&")
        .replace(/</g, "<")
        .replace(/>/g, ">")
        .replace(/"/g, "&quot;");
}

function money(value, currency) {
    if (typeof value !== "number" || !isFinite(value)) return "—";
    const n = Math.round(value).toLocaleString("en-US");
    return currency ? currency + " " + n : n;
}

function shortMoney(value) {
    if (value >= 10000) return (value / 1000).toFixed(1).replace(/\.0$/, "") + "k";
    return String(Math.round(value));
}

/* Category sums. flights/hotels/transport cost lives on the top-level
   items; activity costs live on the day-card lines (kind === "activity"). */
function categorySplit(itin) {
    const sum = (items) =>
        (items || []).reduce((acc, it) => {
            const c = it && it.cost;
            return acc + (typeof c === "number" && isFinite(c) && c >= 0 ? c : 0);
        }, 0);
    const acts = [];
    (itin.days || []).forEach((d) => {
        (d.activities || []).forEach((a) => {
            if (a.kind === "activity") acts.push(a);
        });
    });
    return {
        flights: sum(itin.flights),
        hotels: sum(itin.hotels),
        transport: sum(itin.transport),
        activities: sum(acts),
    };
}

function donutSvg(split) {
    const total =
        split.flights + split.hotels + split.activities + split.transport;
    if (!total) {
        return '<div class="ts-empty">No verified prices to split yet.</div>';
    }
    const r = 40;
    const c = 2 * Math.PI * r;
    let offset = 0;
    const arcs = ["flights", "hotels", "activities", "transport"]
        .filter((k) => split[k] > 0)
        .map((k) => {
            const len = (split[k] / total) * c;
            const arc =
                '<circle r="' + r + '" cx="60" cy="60" fill="none" stroke="' +
                TS_COLORS[k] + '" stroke-width="16" stroke-dasharray="' +
                len + " " + (c - len) + '" stroke-dashoffset="' + -offset + '"/>';
            offset += len;
            return arc;
        })
        .join("");
    const center =
        '<text x="60" y="57" text-anchor="middle" class="ts-hole-label">' +
        shortMoney(total) +
        '</text><text x="60" y="73" text-anchor="middle" class="ts-hole-sub">verified</text>';
    return (
        '<svg viewBox="0 0 120 120" role="img" aria-label="Verified cost split">' +
        '<circle r="40" cx="60" cy="60" fill="none" stroke="#ECE4D6" stroke-width="16"/>' +
        '<g transform="rotate(-90 60 60)">' + arcs + "</g>" + center + "</svg>"
    );
}

/* renderTripSummary(itinerary_json) — budget card only.
   (The old "Full report →" link was removed in 3B.4: on the chat page
   the left half already shows the full report.) */
function renderTripSummary(itin) {
    const section = document.getElementById("tripSummary");
    if (!section || !itin || !itin.trip) return;

    const trip = itin.trip;
    const totals = itin.totals || {};
    const currency = totals.currency || trip.currency || "";
    const budget =
        typeof totals.budget_total === "number" && totals.budget_total > 0
            ? totals.budget_total
            : (typeof trip.budget_total === "number" ? trip.budget_total : 0);
    const verified =
        typeof totals.verified_cost === "number" ? totals.verified_cost : 0;
    const unverified =
        typeof totals.unverified_items === "number" ? totals.unverified_items : 0;

    const pct =
        budget > 0
            ? Math.min(100, (verified / budget) * 100)
            : verified > 0
                ? 100
                : 0;
    const over = budget > 0 && verified > budget;

    const origin = trip.origin ? escapeHtml(String(trip.origin)) : "";
    const dest = trip.destination ? escapeHtml(String(trip.destination)) : "Your trip";
    const title = origin ? origin + " → " + dest : dest;
    const days =
        (typeof trip.days === "number" ? trip.days : "?") +
        (trip.days === 1 ? " day" : " days") +
        (currency ? " · " + escapeHtml(String(currency)) : "");

    const budgetLine =
        budget > 0
            ? money(verified, currency) + " of " + money(budget, currency)
            : money(verified, currency) + " verified";
    const remainingLine =
        budget > 0
            ? "<span>Remaining <b>" +
              money(Math.max(budget - verified, 0), currency) +
              "</b></span>"
            : "";
    const unverifiedLine =
        unverified > 0
            ? '<span class="ts-warn">' +
              unverified +
              (unverified === 1 ? " price unverified" : " prices unverified") +
              "</span>"
            : '<span class="ts-ok">All prices verified</span>';

    const split = categorySplit(itin);
    const legend =
        ["flights", "hotels", "activities", "transport"]
            .filter((k) => split[k] > 0)
            .map(
                (k) =>
                    '<li><span class="sw" style="background:' +
                    TS_COLORS[k] +
                    '"></span>' +
                    TS_LABELS[k] +
                    "<b>" +
                    money(split[k], currency) +
                    "</b></li>"
            )
            .join("") ||
        '<li class="ts-empty">Nothing priced yet</li>';

    section.innerHTML =
        '<div class="ts-head">' +
        '<div><span class="ts-eyebrow">Trip summary</span>' +
        "<h2>" + title + "</h2></div>" +
        '<span class="ts-chip">' + days + "</span>" +
        "</div>" +
        '<div class="ts-grid">' +
        '<div class="ts-budget">' +
        '<div class="ts-budget-top"><span>Verified spend vs budget</span>' +
        "<strong>" + budgetLine + "</strong></div>" +
        '<div class="ts-bar"><div class="ts-bar-fill' +
        (over ? " over" : "") +
        '" style="width:' + pct.toFixed(1) + '%"></div></div>' +
        '<div class="ts-budget-legend"><span>Verified <b>' +
        money(verified, currency) +
        "</b></span>" +
        remainingLine +
        unverifiedLine +
        "</div>" +
        "</div>" +
        '<div class="ts-split"><div class="ts-donut">' +
        donutSvg(split) +
        '</div><ul class="ts-legend">' +
        legend +
        "</ul></div>" +
        "</div>";

    section.classList.remove("hidden");
}

/* ============================================================
   Structured full report (3B.4) — bookings, day cards, note.
   ============================================================ */

function costChip(cost, currency, kind, item) {
    // Flagged ground estimate (3C.2): show ≈ X (est.) — display only,
    // never part of any verified sum.
    if (
        item &&
        item.estimated &&
        typeof item.estimated_cost === "number" &&
        isFinite(item.estimated_cost)
    ) {
        return (
            '<span class="rc-cost est">≈ ' +
            money(item.estimated_cost, item.currency || currency) +
            " (est.)</span>"
        );
    }
    if (typeof cost === "number" && isFinite(cost)) {
        return '<span class="rc-cost">' + money(cost, currency) + "</span>";
    }
    if (kind === "hotel") {
        // hotel totals are counted once in the summary — a per-day
        // "unverified" chip on every stay line would misstate things
        return '<span class="rc-cost muted">in stay total</span>';
    }
    return '<span class="rc-cost unverified">unverified</span>';
}

/* Bookings strip + day-card accordions + good-to-know note. */
function renderItinerary(itin) {
    if (!itin || !itin.trip) return "";
    const currency =
        (itin.totals && itin.totals.currency) || itin.trip.currency || "";
    let html = "";

    // ---- bookings strip ------------------------------------------
    const flights = (itin.flights || []).filter(Boolean);
    const hotels = (itin.hotels || []).filter(Boolean);
    const transport = (itin.transport || []).filter(Boolean);
    if (flights.length || hotels.length || transport.length) {
        html += '<div class="rc-bookings">';
        flights.forEach((f) => {
            const status = f.status
                ? '<span class="rc-status' +
                  (/delay/i.test(String(f.status)) ? " bad" : "") +
                  '">' + escapeHtml(String(f.status)) + "</span>"
                : "";
            html +=
                '<div class="rc-book"><span class="rc-ico" aria-hidden="true">✈</span>' +
                "<div><b>" + escapeHtml(String(f.description || "Flight")) +
                "</b>" + status + "</div></div>";
        });
        hotels.forEach((h) => {
            const why = h.why
                ? '<span class="rc-sub">' + escapeHtml(String(h.why)) + "</span>"
                : "";
            const price =
                typeof h.cost === "number"
                    ? '<span class="rc-cost">' + money(h.cost, currency) + "</span>"
                    : '<span class="rc-cost unverified">unverified</span>';
            html +=
                '<div class="rc-book"><span class="rc-ico" aria-hidden="true">🏨</span>' +
                "<div><b>" + escapeHtml(String(h.name || "Stay")) + "</b>" + why +
                "</div>" + price + "</div>";
        });
        transport.forEach((t) => {
            const why = t.why
                ? '<span class="rc-sub">' + escapeHtml(String(t.why)) + "</span>"
                : "";
            html +=
                '<div class="rc-book"><span class="rc-ico" aria-hidden="true">🚆</span>' +
                "<div><b>" + escapeHtml(String(t.description || "Transport")) +
                "</b>" + why +
                "</div>" +
                costChip(t.cost, t.currency || currency, "transport", t) +
                "</div>";
        });
        html += "</div>";
    }

    // ---- booking deep-links (U3) ------------------------------------
    const bl = itin.booking_links || {};
    const blBtns = [];
    if (bl.flights) {
        blBtns.push(
            '<a class="rc-booklink" href="' + escapeHtml(bl.flights) +
            '" target="_blank" rel="noopener noreferrer">✈ Find flights</a>'
        );
    }
    if (bl.hotels) {
        blBtns.push(
            '<a class="rc-booklink" href="' + escapeHtml(bl.hotels) +
            '" target="_blank" rel="noopener noreferrer">🏨 Find hotels</a>'
        );
    }
    if (blBtns.length) {
        html += '<div class="rc-booklinks">' + blBtns.join("") + "</div>";
    }

    // ---- day cards (native <details> = zero-JS interactivity) -----
    const days = itin.days || [];
    html += '<div class="rc-days">';
    days.forEach((card, i) => {
        const acts = card.activities || [];
        const open = i === 0 ? " open" : "";
        const wx = card.weather || null;
        const wxChip =
            wx && wx.icon
                ? '<span class="rc-wx" title="' +
                  escapeHtml(String(wx.label || "")) +
                  '">' +
                  escapeHtml(String(wx.icon)) +
                  (wx.temp_max != null
                      ? " " + Math.round(Number(wx.temp_max)) + "°"
                      : "") +
                  "</span>"
                : "";
        html +=
            '<details class="rc-day"' + open + ">" +
            '<summary><span class="rc-daynum">Day ' +
            (card.day != null ? card.day : i + 1) +
            '</span><span class="rc-daysum">' +
            escapeHtml(String(card.summary || acts.length + " items")) +
            "</span>" + wxChip +
            '<span class="rc-chev" aria-hidden="true"></span></summary>';
        if (acts.length) {
            html += '<div class="rc-acts">';
            acts.forEach((a) => {
                const time = a.time && a.time !== "—" ? a.time : "•";
                html +=
                    '<div class="rc-act">' +
                    '<span class="rc-time">' + escapeHtml(String(time)) + "</span>" +
                    '<span class="rc-name">' + escapeHtml(String(a.activity || "")) + "</span>" +
                    costChip(a.cost, a.currency || currency, a.kind, a) +
                    "</div>";
            });
            html += "</div>";
        } else {
            html += '<div class="rc-acts"><div class="rc-empty">Nothing planned yet.</div></div>';
        }
        html += "</details>";
    });
    html += "</div>";

    // ---- grounded facts ------------------------------------------
    const note = String(itin.good_to_know || "").trim();
    if (note) {
        html +=
            '<div class="rc-note"><b>Good to know</b><p>' +
            escapeHtml(note).replace(/\n/g, "<br>") +
            "</p></div>";
    }

    // ---- visa / entry check (U4) — sourced card, only when grounded
    const visa = itin.visa;
    if (visa && visa.found) {
        const srcLinks = (visa.sources || [])
            .map(function (s) {
                return (
                    '<a href="' + escapeHtml(String(s.url || "#")) +
                    '" target="_blank" rel="noopener noreferrer">' +
                    escapeHtml(String(s.title || "source")) + "</a>"
                );
            })
            .join(" · ");
        html +=
            '<div class="rc-note rc-visa"><b>Entry rules · ' +
            escapeHtml(String(visa.origin_country || "")) + " → " +
            escapeHtml(String(visa.destination_country || "")) + "</b><p>" +
            escapeHtml(String(visa.summary || "")) + "</p>" +
            (srcLinks
                ? '<p class="rc-visa-src">Sources: ' + srcLinks + "</p>"
                : "") +
            "</div>";
    }
    return html;
}

/* ============================================================
   Charts (3B.4) — budget spent/left, cost per day, categories.
   All derived from verified numbers only.
   ============================================================ */

function chartHead(eyebrow, title) {
    return (
        '<div class="ch-head"><span class="ts-eyebrow">' + eyebrow +
        "</span><h3>" + title + "</h3></div>"
    );
}

/* Verified activity/transport spend per day (vertical bars). */
function dayBarsHtml(itin) {
    const days = (itin && itin.days) || [];
    if (!days.length) return "";
    const currency =
        (itin.totals && itin.totals.currency) ||
        (itin.trip && itin.trip.currency) || "";
    const vals = days.map((card) =>
        (card.activities || []).reduce((sum, a) => {
            const c = a && a.cost;
            return sum +
                (typeof c === "number" && isFinite(c) && c >= 0 ? c : 0);
        }, 0)
    );
    const max = Math.max.apply(null, vals.concat([0]));
    if (max <= 0) {
        return (
            '<div class="ch-card">' + chartHead("Spend shape", "Cost per day") +
            '<div class="ts-empty">No verified per-day spend yet — unverified prices are never charted.</div></div>'
        );
    }
    const bars = days
        .map((card, i) => {
            const v = vals[i];
            const pct = Math.max(4, Math.round((v / max) * 100));
            const label = v > 0 ? shortMoney(v) : "";
            return (
                '<div class="ch-day" title="Day ' +
                (card.day != null ? card.day : i + 1) + ": " +
                money(v, currency) + '">' +
                '<span class="ch-val">' + label + "</span>" +
                '<div class="ch-bar" style="height:' + pct + '%"></div>' +
                '<span class="ch-lbl">D' + (card.day != null ? card.day : i + 1) + "</span>" +
                "</div>"
            );
        })
        .join("");
    return (
        '<div class="ch-card">' + chartHead("Spend shape", "Cost per day") +
        '<div class="ch-days">' + bars + "</div>" +
        '<p class="ch-note">Verified activity &amp; transport spend per day — flights and stays are counted once in the totals.</p>' +
        "</div>"
    );
}

/* Spent vs remaining budget (horizontal stacked bar + big numbers). */
function budgetSplitHtml(itin) {
    if (!itin || !itin.trip) return "";
    const t = itin.totals || {};
    const currency = t.currency || itin.trip.currency || "";
    const budget =
        typeof t.budget_total === "number" && t.budget_total > 0
            ? t.budget_total
            : (typeof itin.trip.budget_total === "number" ? itin.trip.budget_total : 0);
    const spent = typeof t.verified_cost === "number" ? t.verified_cost : 0;
    const left = Math.max(budget - spent, 0);
    const pct = budget > 0 ? Math.min(100, (spent / budget) * 100) : spent > 0 ? 100 : 0;
    const unverified = t.unverified_items || 0;
    const verdict = t.within_budget
        ? '<span class="ch-ok">✅ Within budget</span>'
        : '<span class="ch-warn">❌ Over budget</span>';
    return (
        '<div class="ch-card">' + chartHead("Budget", "Spent vs left") +
        '<div class="ch-amounts">' +
        '<div><span>Verified spent</span><b>' + money(spent, currency) + "</b></div>" +
        '<div><span>Left</span><b>' + money(left, currency) + "</b></div>" +
        "</div>" +
        '<div class="ch-split"><div class="ch-spent" style="width:' + pct.toFixed(1) + '%"></div></div>' +
        '<div class="ch-legend"><span>of ' + money(budget, currency) + " budget</span>" +
        verdict +
        (unverified > 0
            ? '<span class="ch-warn">' + unverified + " unverified price(s) not counted</span>"
            : '<span class="ch-ok">all prices verified</span>') +
        "</div></div>"
    );
}

/* Category comparison (horizontal bars, relative to the biggest slice). */
function categoryBarsHtml(itin) {
    if (!itin || !itin.trip) return "";
    const currency =
        (itin.totals && itin.totals.currency) || itin.trip.currency || "";
    const split = categorySplit(itin);
    const keys = ["flights", "hotels", "activities", "transport"].filter(
        (k) => split[k] > 0
    );
    if (!keys.length) {
        return (
            '<div class="ch-card">' + chartHead("Breakdown", "Where the money goes") +
            '<div class="ts-empty">Nothing priced yet.</div></div>'
        );
    }
    const max = Math.max.apply(null, keys.map((k) => split[k]));
    const rows = keys
        .map((k) => {
            const pct = Math.max(3, Math.round((split[k] / max) * 100));
            return (
                '<div class="ch-cat">' +
                '<span class="ch-cat-lbl">' + TS_LABELS[k] + "</span>" +
                '<div class="ch-cat-track"><div class="ch-cat-fill" style="width:' +
                pct + "%;background:" + TS_COLORS[k] + '"></div></div>' +
                "<b>" + money(split[k], currency) + "</b></div>"
            );
        })
        .join("");
    return (
        '<div class="ch-card">' + chartHead("Breakdown", "Where the money goes") +
        '<div class="ch-cats">' + rows + "</div></div>"
    );
}
