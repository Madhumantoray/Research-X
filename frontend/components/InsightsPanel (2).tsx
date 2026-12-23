import React from 'react';
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer } from 'recharts';
import { Lightbulb, TrendingUp, AlertTriangle, Globe, BarChart2 } from 'lucide-react';

export interface InsightsData {
    top_languages: string[];
    underrepresented_languages: string[];
    dominant_topics: string[];
    insight_summary: string;
}

interface InsightsProps {
    data: InsightsData;
    languageStats: { name: string; value: number }[];
}

const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#ec4899'];

// ── Structured Language Stat Row ─────────────────────────────────────────────
function LanguageStatRow({
    name,
    value,
    total,
    color,
}: {
    name: string;
    value: number;
    total: number;
    color: string;
}) {
    const pct = total > 0 ? Math.round((value / total) * 100) : 0;
    return (
        <div className="flex items-center gap-2 text-sm">
            <span
                className="w-2.5 h-2.5 rounded-full flex-shrink-0"
                style={{ backgroundColor: color }}
            />
            <span className="flex-1 text-gray-700 font-medium truncate">{name}</span>
            <span className="text-gray-400 text-xs tabular-nums">{pct}%</span>
            <div className="w-24 h-1.5 bg-gray-100 rounded-full overflow-hidden">
                <div
                    className="h-full rounded-full transition-all duration-500"
                    style={{ width: `${pct}%`, backgroundColor: color }}
                />
            </div>
        </div>
    );
}

export default function InsightsPanel({ data, languageStats }: InsightsProps) {
    if (!data) return null;

    const totalResults = languageStats.reduce((s, l) => s + l.value, 0);
    const topLang = languageStats[0];
    const topPct = topLang && totalResults > 0
        ? Math.round((topLang.value / totalResults) * 100)
        : 0;

    return (
        <div className="bg-white rounded-xl shadow-lg border border-gray-100 p-6 space-y-7 sticky top-6">
            <h2 className="text-xl font-bold text-gray-900 flex items-center gap-2">
                <Lightbulb className="w-5 h-5 text-amber-500" />
                Research Insights
            </h2>

            {/* ── Key Takeaway ─────────────────────────────────────────────── */}
            <div className="relative overflow-hidden bg-gradient-to-br from-blue-50 to-indigo-50 p-5 rounded-xl border border-blue-100/50 shadow-inner">
                <div className="absolute top-0 right-0 -mt-4 -mr-4 w-24 h-24 bg-blue-500/10 rounded-full blur-xl" />
                <div className="absolute bottom-0 left-0 -mb-4 -ml-4 w-20 h-20 bg-indigo-500/10 rounded-full blur-xl" />
                <h3 className="text-xs font-bold text-blue-600 uppercase tracking-wider mb-2 flex items-center gap-1.5 relative z-10">
                    <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-pulse" />
                    Key Takeaway
                </h3>
                <p className="font-medium text-sm text-gray-800 leading-relaxed relative z-10">
                    {data.insight_summary}
                </p>
            </div>

            {/* ── Structured Language Stats ─────────────────────────────────── */}
            <div className="space-y-3">
                <h3 className="text-sm font-semibold text-gray-700 uppercase tracking-wide flex items-center gap-2">
                    <Globe className="w-4 h-4 text-blue-500" />
                    Language Distribution
                </h3>

                {/* Structured summary row */}
                <div className="flex gap-3">
                    <div className="flex-1 bg-blue-50 rounded-lg p-3 border border-blue-100">
                        <p className="text-xs text-blue-500 font-semibold uppercase tracking-wide">Top Language</p>
                        <p className="text-lg font-bold text-blue-700 mt-0.5">{topLang?.name ?? "—"}</p>
                        <p className="text-xs text-blue-400">{topPct}% of results</p>
                    </div>
                    <div className="flex-1 bg-rose-50 rounded-lg p-3 border border-rose-100">
                        <p className="text-xs text-rose-500 font-semibold uppercase tracking-wide">Gap</p>
                        <p className="text-sm font-bold text-rose-700 mt-0.5 leading-snug">
                            {data.underrepresented_languages.length > 0
                                ? `${data.underrepresented_languages[0]} underrepresented`
                                : "No major gaps"}
                        </p>
                        <p className="text-xs text-rose-400">
                            {data.underrepresented_languages.length} language{data.underrepresented_languages.length !== 1 ? "s" : ""} missing
                        </p>
                    </div>
                </div>

                {/* Per-language progress bars */}
                <div className="space-y-2 pt-1">
                    {languageStats.slice(0, 6).map((lang, index) => (
                        <LanguageStatRow
                            key={lang.name}
                            name={lang.name}
                            value={lang.value}
                            total={totalResults}
                            color={COLORS[index % COLORS.length]}
                        />
                    ))}
                </div>

                {/* Pie chart (compact) */}
                <div className="h-36 w-full mt-2">
                    <ResponsiveContainer width="100%" height="100%">
                        <PieChart>
                            <Pie
                                data={languageStats}
                                cx="50%"
                                cy="50%"
                                innerRadius={30}
                                outerRadius={55}
                                paddingAngle={4}
                                dataKey="value"
                            >
                                {languageStats.map((entry, index) => (
                                    <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                                ))}
                            </Pie>
                            <Tooltip
                                formatter={(value, name) => {
                                    const count = Number(value);
                                    return [
                                        `${count} result${count !== 1 ? "s" : ""} (${Math.round((count / totalResults) * 100)}%)`,
                                        name,
                                    ];
                                }}
                            />
                        </PieChart>
                    </ResponsiveContainer>
                </div>
                <p className="text-xs text-center text-gray-400 -mt-1">
                    Cross-lingual distribution across {totalResults} results from {languageStats.length} sources
                </p>
            </div>

            {/* ── Dominant Topics ──────────────────────────────────────────── */}
            <div className="space-y-3">
                <h3 className="text-sm font-semibold text-gray-700 uppercase tracking-wide flex items-center gap-2">
                    <TrendingUp className="w-4 h-4 text-emerald-500" />
                    Dominant Topics
                </h3>
                <div className="flex flex-wrap gap-2">
                    {data.dominant_topics.map((topic, i) => (
                        <span
                            key={i}
                            className="px-2.5 py-1 bg-gray-100 text-gray-700 rounded-md text-xs font-medium border border-gray-200 hover:bg-indigo-50 hover:border-indigo-200 hover:text-indigo-700 transition-colors cursor-default"
                        >
                            {topic}
                        </span>
                    ))}
                </div>
            </div>

            {/* ── Cross-Lingual Gaps ───────────────────────────────────────── */}
            {data.underrepresented_languages.length > 0 && (
                <div className="space-y-3 pt-4 border-t border-gray-100">
                    <h3 className="text-sm font-semibold text-gray-700 uppercase tracking-wide flex items-center gap-2">
                        <AlertTriangle className="w-4 h-4 text-rose-500" />
                        Cross-Lingual Gaps
                    </h3>
                    <p className="text-xs text-gray-500">
                        The following languages have critically low representation in this search.
                        This is a known limitation of current web crawling coverage.
                    </p>
                    <div className="flex flex-wrap gap-2">
                        {data.underrepresented_languages.map((lang, i) => (
                            <span
                                key={i}
                                className="px-2 py-1 bg-rose-50 text-rose-700 rounded-md text-xs font-medium border border-rose-100"
                            >
                                {lang}
                            </span>
                        ))}
                    </div>
                </div>
            )}

            {/* ── ML System Attribution ────────────────────────────────────── */}
            <div className="pt-4 border-t border-gray-100">
                <div className="flex items-center gap-2 text-xs text-gray-400">
                    <BarChart2 className="w-3.5 h-3.5" />
                    <span>Ranked by HybridRanker · KMeans clustering · TF-IDF + Gemini labels</span>
                </div>
            </div>
        </div>
    );
}
