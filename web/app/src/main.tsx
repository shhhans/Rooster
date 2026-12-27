import { createRoot } from 'react-dom/client'
import { RoosterApp } from './RoosterApp'
import './index.css'

const container = document.getElementById('root')
if (!container) {
  throw new Error('Rooster web app root element #root was not found')
}

createRoot(container).render(<RoosterApp />)
