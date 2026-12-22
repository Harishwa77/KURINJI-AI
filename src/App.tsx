/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */
import { useMemo, useState } from 'react';
import { ClusterMapView } from './components/ClusterMapView';
import { EvidenceInspectorView } from './components/EvidenceInspectorView';
import { MysteryQueueView } from './components/MysteryQueueView';
import { ScorecardView } from './components/ScorecardView';
import { UploadRunView } from './components/UploadRunView';
import { exportPredictionsCsv } from './lib/csvExport';
import {
  BENCHMARK_CALIBRATION,
  BENCHMARK_SOURCE_LABEL,
  buildMissionPredictions,
  CLUSTER_SUMMARIES,
  HABITAT_PRIOR_TABLE,
  ROC_CURVE_POINTS,
  STRESS_SCORECARD,
} from './lib/missionData';
import {
  NavTab,
  PipelineRunResult,
  PredictionRow,
  ReplayMode,
  ScorecardRow,
} from './types/mission02';

const NAV_ITEMS: { id: NavTab; label: string }[] = [
  { id: 'upload', label: 'Upload' },
  { id: 'queue', label: 'Queue' },
  { id: 'inspector', label: 'Inspector' },
  { id: 'clusters', label: 'Clusters' },
  { id: 'scorecard', label: 'Scorecard' },
];

const DEMO_SCORECARD: ScorecardRow[] = STRESS_SCORECARD.map((r) => ({ ...r }));

export default function App() {
  const demoRows = useMemo(() => buildMissionPredictions(), []);
  const [activeTab, setActiveTab] = useState<NavTab>('queue');
  const [replayMode, setReplayMode] = useState<ReplayMode>('snapshot');
  const [selectedSampleId, setSelectedSampleId] = useState<string>(
    CLUSTER_SUMMARIES[0]?.medoid_sample_id ?? demoRows[0]?.sample_id ?? 'UPL_0083'
  );
  const [uploadedResult, setUploadedResult] = useState<PipelineRunResult | null>(null);

  const baseRows = uploadedResult ? uploadedResult.rows : demoRows;
  const activeClusters = uploadedResult ? uploadedResult.clusters : CLUSTER_SUMMARIES;
  const activeScorecard = uploadedResult ? uploadedResult.scorecard : DEMO_SCORECARD;
  const activeRocPoints = uploadedResult ? uploadedResult.rocPoints : ROC_CURVE_POINTS;
  const activeHabitatPriors = uploadedResult
    ? uploadedResult.habitatPriors
    : HABITAT_PRIOR_TABLE;
  const sourceLabel = uploadedResult
    ? uploadedResult.sourceLabel
    : BENCHMARK_SOURCE_LABEL;
  const isRealUpload = Boolean(uploadedResult?.isRealUpload);

  // Apply deterministic dataset replay transforms for instant stress testing
  const activeRows: PredictionRow[] = useMemo(() => {
    if (replayMode === 'snapshot') return baseRows;
    if (replayMode === 'stress_minus5db') {
      return baseRows
        .map((r) => {
          const newSnr = Math.max(-5.5, Number((r.snr_db - 4.8).toFixed(1)));
          const downgradedConf = Math.max(0.18, Number((r.cal_confidence * 0.88).toFixed(3)));
          const flippedToReview =
            r.triage_status === 'KNOWN_SPECIES' && downgradedConf < 0.68;
          return {
            ...r,
            snr_db: newSnr,
            cal_confidence: downgradedConf,
            triage_status: flippedToReview ? 'REVIEW_CONFLICT_OR_LOW_CONF' : r.triage_status,
            conflict_flag: flippedToReview ? true : r.conflict_flag,
            conflict_type: flippedToReview ? 'LOW_SIGNAL_AMBIGUITY' : r.conflict_type,
            priority_score: flippedToReview
              ? Math.min(0.95, Number((r.priority_score + 0.28).toFixed(3)))
              : r.priority_score,
            explanation_1line: flippedToReview
              ? `Stress replay (-4.8 dB rain injection) reduced confidence to ${(downgradedConf * 100).toFixed(1)}%; safely abstained.`
              : r.explanation_1line,
          };
        })
        .sort((a, b) => b.priority_score - a.priority_score);
    }
    return baseRows.map((r, i) => {
      if (i > 4 && i % 5 === 0 && r.image_present) {
        return {
          ...r,
          image_present: false,
          blur_score: 0.0,
          evidence: {
            ...r.evidence,
            image_url: null,
            weights: { audio: 0.82, image: 0.0, meta: 0.18 },
            image_conf: null,
          },
          explanation_1line:
            'Real-drop audit simulation: camera frame dropped; audio + ecology fallback preserved calibration.',
        };
      }
      return r;
    });
  }, [baseRows, replayMode]);

  const selectedSample =
    activeRows.find((r) => r.sample_id === selectedSampleId) ?? activeRows[0];

  const handleSelectSample = (sampleId: string) => {
    setSelectedSampleId(sampleId);
    setActiveTab('inspector');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleJumpToDemo = (
    story: 'known_win' | 'conflict_catch' | 'novel_cluster' | 'noise_scrub'
  ) => {
    const target = activeRows.find((r) => r.evidence.demo_story === story);
    if (target) {
      handleSelectSample(target.sample_id);
    }
  };

  const handleRunComplete = (result: PipelineRunResult) => {
    setUploadedResult(result);
    setReplayMode('snapshot');
    if (result.rows.length > 0) {
      setSelectedSampleId(result.rows[0].sample_id);
    }
  };

  const handleResetToDemo = () => {
    setUploadedResult(null);
    setReplayMode('snapshot');
    setSelectedSampleId(CLUSTER_SUMMARIES[0]?.medoid_sample_id ?? demoRows[0]?.sample_id ?? 'UPL_0083');
  };

  return (
    <div className="min-h-screen flex flex-col bg-canvas text-ink">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 bg-surface/95 backdrop-blur border-b border-line">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-8">
          <button
            onClick={() => setActiveTab('queue')}
            className="text-base sm:text-lg font-semibold tracking-tight text-ink whitespace-nowrap shrink-0"
          >
            Kurinji AI
          </button>

          <nav
            aria-label="Primary sections"
            className="hidden md:flex items-center gap-6 text-sm font-medium"
          >
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className={`py-1 whitespace-nowrap shrink-0 transition-colors border-b-2 ${
                    active
                      ? 'text-ink border-accent'
                      : 'text-ink-secondary border-transparent hover:text-ink'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <button
            onClick={() =>
              exportPredictionsCsv(activeRows, `preds_${isRealUpload ? 'uploaded' : replayMode}.csv`)
            }
            className="px-3.5 py-2 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            Export CSV
          </button>
        </div>

        <div className="md:hidden border-t border-line px-3 py-1.5 flex items-center gap-1 overflow-x-auto thin-scroll">
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded whitespace-nowrap shrink-0 ${
                  active ? 'bg-accent text-white' : 'text-ink-secondary'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </header>

      <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 sm:px-6 py-6 sm:py-8">
        {activeTab === 'upload' && (
          <UploadRunView
            isRealUpload={isRealUpload}
            lastResult={uploadedResult}
            onRunComplete={handleRunComplete}
            onResetToDemo={handleResetToDemo}
            onNavigateTab={(tab) => setActiveTab(tab)}
            onSelectSample={handleSelectSample}
          />
        )}
        {activeTab === 'queue' && (
          <MysteryQueueView
            rows={activeRows}
            clusterCount={activeClusters.length}
            sourceLabel={sourceLabel}
            isRealUpload={isRealUpload}
            replayMode={replayMode}
            onReplayModeChange={setReplayMode}
            onSelectSample={handleSelectSample}
            onJumpToDemo={handleJumpToDemo}
            onOpenUpload={() => setActiveTab('upload')}
          />
        )}
        {activeTab === 'inspector' && (
          <EvidenceInspectorView
            sample={selectedSample}
            allRows={activeRows}
            habitatPriorsMap={activeHabitatPriors}
            onSelectSample={handleSelectSample}
          />
        )}
        {activeTab === 'clusters' && (
          <ClusterMapView
            rows={activeRows}
            clusters={activeClusters}
            onSelectSample={handleSelectSample}
          />
        )}
        {activeTab === 'scorecard' && (
          <ScorecardView
            scorecard={activeScorecard}
            rocPoints={activeRocPoints}
            calibration={uploadedResult?.calibration ?? BENCHMARK_CALIBRATION}
            sourceLabel={sourceLabel}
            isRealUpload={isRealUpload}
          />
        )}
      </main>

      <footer className="border-t border-line bg-surface mt-auto">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-4 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-ink-muted">
          <span>Kurinji AI · Nilgiri Biodiversity Discovery Observatory</span>
          <span>
            {isRealUpload
              ? 'Live Uploaded Dataset Active'
              : 'Benchmark Replay Snapshot · 102 Unique Records · Upload Real Data Anytime'}
          </span>
        </div>
      </footer>
    </div>
  );
}
