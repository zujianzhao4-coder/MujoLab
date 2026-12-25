import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from '@/App';
import '@/index.css';

const rootEl = document.getElementById('app-root');
const bootWindow = window as unknown as { __MUJOLAB_ROOT_MOUNTED__?: boolean };
if (rootEl && !bootWindow.__MUJOLAB_ROOT_MOUNTED__) {
  bootWindow.__MUJOLAB_ROOT_MOUNTED__ = true;
  ReactDOM.createRoot(rootEl).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>,
  );
}
