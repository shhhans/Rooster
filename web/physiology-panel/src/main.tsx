import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import PhysiologyPanelApp from './PhysiologyPanelApp'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <PhysiologyPanelApp />
  </StrictMode>,
)
