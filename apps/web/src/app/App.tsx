import { Sidebar } from '../components/Sidebar';
import { Topbar } from '../components/Topbar';
import { UploadPage } from '../pages/upload/UploadPage';
import { ComparePage } from '../pages/compare/ComparePage';
import { StudioPage } from '../pages/studio/StudioPage';
import { useEditedModel } from '../three/useEditedModel';
import { SimulationProvider, useSimulation, type Step } from '../state/simulationStore';

const TITLES: Record<Step, string> = {
  upload: '1. Fotoğraf Yükleme ve Biyometrik Doğrulama',
  studio: '2. 3D Model Stüdyosu ve Burun Düzenleme',
  compare: '3. Öncesi / Sonrası Karşılaştırma',
};

function Shell() {
  const { step } = useSimulation();
  // Loaded once here so studio and compare show the very same model, masks and "after" mesh.
  const edit = useEditedModel();
  return (
    <div className="app">
      <Sidebar />
      <main className="main">
        {/* Studio and compare render their own top bar with page actions. */}
        {step === 'upload' && <Topbar title={TITLES[step]} />}
        {/* Upload stays mounted so its files and job survive navigating to later steps. */}
        <div className="upload-page" hidden={step !== 'upload'}>
          <UploadPage />
        </div>
        {step === 'studio' && <StudioPage edit={edit} />}
        {step === 'compare' && <ComparePage edit={edit} />}
      </main>
    </div>
  );
}

export function App() {
  return (
    <SimulationProvider>
      <Shell />
    </SimulationProvider>
  );
}
