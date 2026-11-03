/* Trip report page logic (steps 3.7 / 3B.4).
   Renders the shared summary card, the budget/day/category charts, and
   the structured day-by-day report — and wires Copy link / Download PDF. */

(function () {
    const data = window.TRIP_DATA;
    const trip = (data && data.trip) || {};

    // ---- hero title + meta ------------------------------------------
    const origin = trip.origin ? String(trip.origin) : "";
    const dest = trip.destination ? String(trip.destination) : "";
    const titleEl = document.getElementById("reportTitle");
    if (titleEl) {
        titleEl.textContent =
            origin && dest ? origin + " → " + dest : dest || "Your trip";
    }

    const metaEl = document.getElementById("reportMeta");
    if (metaEl) {
        const bits = [];
        if (typeof trip.days === "number") {
            bits.push(trip.days + (trip.days === 1 ? " day" : " days"));
        }
        if (trip.currency) bits.push(String(trip.currency));
        if (Array.isArray(trip.interests) && trip.interests.length) {
            bits.push(trip.interests.join(", "));
        }
        metaEl.textContent = bits.join(" · ") || "Itinerary ready";
    }

    if (!data) return;

    // ---- booking deep-links (U3) ------------------------------------
    const linksEl = document.getElementById("reportBookLinks");
    const links = data.booking_links || {};
    if (linksEl) {
        const esc = (s) =>
            String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
        const btns = [];
        if (links.flights) {
            btns.push(
                '<a class="booklink" href="' + esc(links.flights) +
                '" target="_blank" rel="noopener noreferrer">✈ Find flights</a>'
            );
        }
        if (links.hotels) {
            btns.push(
                '<a class="booklink" href="' + esc(links.hotels) +
                '" target="_blank" rel="noopener noreferrer">🏨 Find hotels</a>'
            );
        }
        linksEl.innerHTML = btns.join("");
    }

    // ---- summary card + charts (3B.4) -------------------------------
    renderTripSummary(data);
    const charts = document.getElementById("reportCharts");
    if (charts) {
        charts.innerHTML =
            budgetSplitHtml(data) +
            categoryBarsHtml(data) +
            dayBarsHtml(data);
    }

    // ---- structured day-by-day report (3B.4) ------------------------
    const itin = document.getElementById("reportItinerary");
    if (itin) itin.innerHTML = renderItinerary(data);
})();

function copyTripLink() {
    const url = window.location.href;
    const done = (btn) => {
        const b = btn || document.querySelector(".copy-btn");
        if (!b) return;
        const original = b.textContent;
        b.textContent = "Copied!";
        setTimeout(() => { b.textContent = original; }, 1600);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(url).then(
            () => done(),
            () => fallbackCopy(url, done)
        );
    } else {
        fallbackCopy(url, done);
    }
}

function fallbackCopy(text, done) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
        document.execCommand("copy");
        done();
    } catch (e) {
        /* clipboard unavailable — the URL is in the address bar anyway */
    }
    document.body.removeChild(ta);
}

function downloadPDF() {
    const node = document.getElementById("printable");
    if (!node || typeof html2pdf === "undefined") return;
    const thread = window.TRIP_THREAD || "trip";
    html2pdf()
        .set({
            margin: 10,
            filename: "trip-report-" + thread + ".pdf",
            html2canvas: { scale: 2, useCORS: true },
            jsPDF: { unit: "mm", format: "a4", orientation: "portrait" },
        })
        .from(node)
        .save();
}
