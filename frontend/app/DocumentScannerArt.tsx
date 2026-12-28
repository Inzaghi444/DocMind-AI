import type { CSSProperties } from "react";

export function DocumentScannerArt() {
  const mono = { fontFamily: "var(--font-geist-mono), ui-monospace, monospace" } as const;
  return (
    <svg
      viewBox="0 0 280 236"
      className="h-auto w-full max-w-[280px]"
      role="img"
      aria-label="Ilustrasi dokumen dipindai dengan sitasi halaman p.1 dan p.2 serta stempel lokal"
    >
      {/* Latar kertas */}
      <rect
        x="38"
        y="14"
        width="204"
        height="208"
        rx="16"
        style={{ fill: "#e8e1d2" }}
      />

      {/* Tanda registrasi */}
      <g stroke="var(--ink-3)" strokeWidth="1.2" opacity="0.7">
        <path d="M22 24v8M18 28h8" />
        <path d="M254 200v8M250 204h8" />
      </g>

      {/* Lembar belakang */}
      <g transform="rotate(7 150 120)">
        <rect
          x="86"
          y="26"
          width="142"
          height="184"
          rx="8"
          style={{ fill: "var(--surface)" }}
        />
        <rect
          x="86"
          y="26"
          width="142"
          height="184"
          rx="8"
          fill="none"
          style={{ stroke: "var(--hairline-strong)" }}
          strokeWidth="1.5"
        />
      </g>

      {/* Lembar depan: bayangan offset lalu kertas */}
      <rect x="61" y="31" width="156" height="190" rx="8" style={{ fill: "var(--ink)" }} />
      <rect x="55" y="25" width="156" height="190" rx="8" style={{ fill: "#ffffff" }} />
      <rect
        x="55"
        y="25"
        width="156"
        height="190"
        rx="8"
        fill="none"
        style={{ stroke: "var(--hairline-strong)" }}
        strokeWidth="1.5"
      />

      {/* Kepala dokumen */}
      <rect x="69" y="41" width="10" height="10" rx="2" style={{ fill: "var(--accent)" }} />
      <rect
        x="86"
        y="43"
        width="68"
        height="6"
        rx="3"
        style={{ fill: "rgba(26, 24, 20, 0.24)" }}
      />
      <rect
        x="172"
        y="44"
        width="22"
        height="4"
        rx="2"
        style={{ fill: "rgba(26, 24, 20, 0.14)" }}
      />
      <line
        x1="69"
        y1="61"
        x2="197"
        y2="61"
        style={{ stroke: "var(--hairline)" }}
        strokeWidth="1"
      />

      {/* Baris teks */}
      <g style={{ fill: "rgba(26, 24, 20, 0.16)" }}>
        <rect className="art-line" x="69" y="72" width="118" height="4" rx="2" style={{ animationDelay: "80ms" }} />
        <rect className="art-line" x="69" y="82" width="96" height="4" rx="2" style={{ animationDelay: "130ms" }} />
        <rect className="art-line" x="69" y="92" width="108" height="4" rx="2" style={{ animationDelay: "180ms" }} />
      </g>

      {/* Baris yang disorot */}
      <g className="art-line" style={{ animationDelay: "230ms" }}>
        <rect x="63" y="103" width="140" height="20" rx="5" style={{ fill: "var(--accent-soft)" }} />
        <rect x="63" y="103" width="3" height="20" rx="1.5" style={{ fill: "var(--accent)" }} />
        <rect x="72" y="108" width="102" height="4" rx="2" style={{ fill: "rgba(166, 27, 19, 0.55)" }} />
        <rect x="72" y="115" width="70" height="3" rx="1.5" style={{ fill: "rgba(166, 27, 19, 0.28)" }} />
      </g>

      <g style={{ fill: "rgba(26, 24, 20, 0.16)" }}>
        <rect className="art-line" x="69" y="136" width="120" height="4" rx="2" style={{ animationDelay: "300ms" }} />
        <rect className="art-line" x="69" y="146" width="88" height="4" rx="2" style={{ animationDelay: "350ms" }} />
        <rect className="art-line" x="69" y="156" width="104" height="4" rx="2" style={{ animationDelay: "400ms" }} />
        <rect className="art-line" x="69" y="166" width="70" height="4" rx="2" style={{ animationDelay: "450ms" }} />
      </g>

      {/* Nomor halaman */}
      <text
        x="197"
        y="196"
        textAnchor="end"
        fontSize="9"
        className="font-mono"
        style={{ fill: "var(--ink-3)", ...mono }}
      >
        02
      </text>
      <rect x="69" y="190" width="34" height="3" rx="1.5" style={{ fill: "rgba(26, 24, 20, 0.14)" }} />

      {/* Berkas pemindai bergerak */}
      <g className="scan-beam">
        <rect
          x="56"
          y="31"
          width="154"
          height="16"
          style={{ fill: "var(--accent)", opacity: 0.09 }}
        />
        <line
          x1="56"
          y1="39"
          x2="210"
          y2="39"
          style={{ stroke: "var(--accent)" }}
          strokeWidth="1.5"
        />
      </g>

      {/* Tab sitasi mengapung */}
      <g
        className="float-tab"
        style={{ "--tab-rot": "-5deg", animationDelay: "-0.8s" } as CSSProperties}
      >
        <rect x="208" y="65" width="52" height="24" rx="6" style={{ fill: "var(--ink)" }} />
        <rect x="204" y="61" width="52" height="24" rx="6" style={{ fill: "#ffffff" }} />
        <rect
          x="204"
          y="61"
          width="52"
          height="24"
          rx="6"
          fill="none"
          style={{ stroke: "var(--hairline-strong)" }}
          strokeWidth="1.5"
        />
        <circle cx="214" cy="73" r="2.75" style={{ fill: "var(--accent)" }} />
        <text
          x="222"
          y="77.5"
          fontSize="12.5"
          fontWeight="500"
          className="font-mono"
          style={{ fill: "var(--ink)", ...mono }}
        >
          p.1
        </text>
      </g>

      <g
        className="float-tab"
        style={{ "--tab-rot": "4deg", animationDelay: "-2.4s" } as CSSProperties}
      >
        <rect x="19" y="137" width="48" height="24" rx="6" style={{ fill: "var(--ink)" }} />
        <rect x="15" y="133" width="48" height="24" rx="6" style={{ fill: "var(--accent)" }} />
        <rect
          x="15"
          y="133"
          width="48"
          height="24"
          rx="6"
          fill="none"
          style={{ stroke: "var(--hairline-strong)" }}
          strokeWidth="1.5"
        />
        <text
          x="39"
          y="149.5"
          textAnchor="middle"
          fontSize="12.5"
          fontWeight="500"
          className="font-mono"
          style={{ fill: "#ffffff", ...mono }}
        >
          p.2
        </text>
      </g>

      {/* Stempel lokal */}
      <g className="stamp-mark">
        <circle
          cx="232"
          cy="183"
          r="24"
          fill="none"
          style={{ stroke: "var(--accent)" }}
          strokeWidth="1.5"
        />
        <circle
          cx="232"
          cy="183"
          r="19"
          fill="none"
          style={{ stroke: "var(--accent)" }}
          strokeWidth="0.8"
          strokeDasharray="2 3"
        />
        <text
          x="232"
          y="186.5"
          textAnchor="middle"
          fontSize="8"
          fontWeight="600"
          letterSpacing="1"
          className="font-mono"
          style={{ fill: "var(--accent)", ...mono }}
        >
          LOKAL
        </text>
      </g>
    </svg>
  );
}
