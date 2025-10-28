import React, { useState, useEffect } from 'react';
import axios from 'axios';
import Plot from 'react-plotly.js';

const API_BASE = 'http://localhost:8000';

// realistic list of Tamil Nadu districts (as of recent reorg)
const TAMIL_NADU_DISTRICTS = [
  'Ariyalur','Chengalpattu','Chennai','Coimbatore','Cuddalore','Dharmapuri','Dindigul','Erode',
  'Kallakurichi','Kancheepuram','Kanniyakumari','Karur','Krishnagiri','Madurai','Mayiladuthurai',
  'Nagapattinam','Namakkal','Nilgiris','Perambalur','Pudukkottai','Ramanathapuram','Ranipet',
  'Salem','Sivaganga','Tenkasi','Thanjavur','Theni','Thoothukudi','Tiruchirappalli','Tirunelveli',
  'Tirupattur','Tiruppur','Tiruvallur','Tiruvannamalai','Tiruvarur','Vellore','Villupuram','Virudhunagar'
];

export default function ForecastPanel() {
  const [district, setDistrict] = useState('Chennai');
  const [crop, setCrop] = useState('Tomato');
  const [horizon, setHorizon] = useState(7);
  const [preds, setPreds] = useState(null);
  const [simData, setSimData] = useState(null);
  const [marginReduction, setMarginReduction] = useState(0.2);
  const [costChange, setCostChange] = useState(0.0);
  const [adoption, setAdoption] = useState(0.5);
  const [premium, setPremium] = useState(0.05);

  const [availableDistricts, setAvailableDistricts] = useState(TAMIL_NADU_DISTRICTS);
  const [availableCrops, setAvailableCrops] = useState(['Tomato','Onion','Banana']);
  const [models, setModels] = useState({ xgb: true, arima: true, lstm: true });
  const [overlayForecast, setOverlayForecast] = useState(true);

  useEffect(() => {
    // fetch metadata from backend to populate dropdowns
    axios.get(`${API_BASE}/metadata`).then(r => {
      if (r.data?.districts?.length) setAvailableDistricts(r.data.districts);
      if (r.data?.crops?.length) setAvailableCrops(r.data.crops);
    }).catch(() => {
      // fallback already present
    });
  }, []);

  const runPredict = async () => {
    try {
      const resp = await axios.post(`${API_BASE}/predict`, { district, crop, horizon, models: Object.keys(models).filter(k => models[k]) });
      setPreds(resp.data);
    } catch (e) {
      alert('Prediction failed: ' + (e.response?.data?.detail || e.message));
    }
  };

  const runSim = async () => {
    try {
      const resp = await axios.post(`${API_BASE}/simulate`, { district, crop, days: 120, margin_reduction: marginReduction, cost_change: costChange, adoption, premium });
      // extract arrays
      const baseRec = resp.data.base;
      const directRec = resp.data.direct;
      const digitalRec = resp.data.digital;

      // compute price series and rolling mean
      const dates = baseRec.map(r => r.date);
      const basePrices = baseRec.map(r => r.price);
      const directPrices = directRec.map(r => r.price_direct);
      const digitalPrices = digitalRec.map(r => r.price_effective);

      // rolling mean (window 7)
      const rollMean = (arr, w = 7) => arr.map((_, i) => {
        const start = Math.max(0, i - w + 1);
        const slice = arr.slice(start, i + 1);
        return slice.reduce((a, b) => a + b, 0) / slice.length;
      });

      const rmBase = rollMean(basePrices, 7);

      // histogram trace for base prices
      const histTrace = { x: basePrices, type: 'histogram', name: 'Price distribution', opacity: 0.7 };

      // revenue/profit series if available
      const revenueBase = baseRec.map(r => r.price * (r.quantity || 1));
      const revenueDirect = directRec.map(r => r.price_direct * (r.quantity || 1));
      const profitBase = baseRec.map(r => ((r.price || 0) - (r.cost_per_unit || (r.price * 0.4))) * (r.quantity || 1));
      const profitDirect = directRec.map(r => ((r.price_direct || 0) - ((r.cost_per_unit || (r.price * 0.4)) * (1 + costChange))) * (r.quantity || 1));

      // KPI bar traces
      const totalRevBase = revenueBase.reduce((a, b) => a + b, 0);
      const totalRevDirect = revenueDirect.reduce((a, b) => a + b, 0);
      const totalProfitBase = profitBase.reduce((a, b) => a + b, 0);
      const totalProfitDirect = profitDirect.reduce((a, b) => a + b, 0);

      const kpiBar = {
        x: ['Revenue', 'Profit'],
        y: [totalRevDirect, totalProfitDirect],
        name: 'Scenario',
        type: 'bar'
      };
      const kpiBarBase = {
        x: ['Revenue', 'Profit'],
        y: [totalRevBase, totalProfitBase],
        name: 'Base',
        type: 'bar'
      };

      // price series traces
      const traceBase = { x: dates, y: basePrices, mode: 'lines+markers', name: 'Base price' };
      const traceDirect = { x: dates, y: directPrices, mode: 'lines', name: 'Direct market' };
      const traceDigital = { x: dates, y: digitalPrices, mode: 'lines', name: 'Digital effective' };
      const traceRM = { x: dates, y: rmBase, mode: 'lines', name: '7d rolling mean', line: { dash: 'dash' } };

      setSimData({
        priceTraces: [traceBase, traceRM, traceDirect, traceDigital],
        histTrace,
        kpiTraces: [kpiBarBase, kpiBar],
        cumRevProf: {
          x: dates,
          cumRevBase: revenueBase.reduce((acc, v, i) => { acc.push((acc[i-1]||0) + v); return acc; }, []),
          cumRevDirect: revenueDirect.reduce((acc, v, i) => { acc.push((acc[i-1]||0) + v); return acc; }, []),
          cumProfitBase: profitBase.reduce((acc, v, i) => { acc.push((acc[i-1]||0) + v); return acc; }, []),
          cumProfitDirect: profitDirect.reduce((acc, v, i) => { acc.push((acc[i-1]||0) + v); return acc; }, []),
        }
      });

      // also compute a small sunburst (profit by crop) payload for UI
      const profitByCrop = {};
      baseRec.forEach((r, i) => {
        const c = r.crop || 'unknown';
        profitByCrop[c] = (profitByCrop[c] || 0) + (profitDirect[i] || 0);
      });
      setSimData(s => ({ ...s, profitByCrop }));

    } catch (e) {
      alert('Simulation failed: ' + (e.response?.data?.detail || e.message));
    }
  };

  return (
    <div>
  <div style={{ display: 'flex', gap: 12, alignItems: 'flex-end' }}>
        <div>
          <label>District</label>
          <br />
          <select value={district} onChange={e => setDistrict(e.target.value)}>
            {TAMIL_NADU_DISTRICTS.map(d => <option key={d} value={d}>{d}</option>)}
          </select>
        </div>
        <div>
          <label>Crop</label>
          <br />
          <select value={crop} onChange={e => setCrop(e.target.value)}>
            {availableCrops.map(c => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div>
          <label>Horizon</label>
          <br />
          <input type="number" value={horizon} onChange={e => setHorizon(parseInt(e.target.value || '7'))} />
        </div>
        <div>
          <button onClick={runPredict}>Predict</button>
        </div>
        <div style={{ marginLeft: 8 }}>
          <label style={{ display: 'block' }}>Models</label>
          <label><input type='checkbox' checked={models.xgb} onChange={e => setModels(m => ({ ...m, xgb: e.target.checked }))} /> XGB/RF</label>
          <label style={{ marginLeft: 6 }}><input type='checkbox' checked={models.arima} onChange={e => setModels(m => ({ ...m, arima: e.target.checked }))} /> ARIMA</label>
          <label style={{ marginLeft: 6 }}><input type='checkbox' checked={models.lstm} onChange={e => setModels(m => ({ ...m, lstm: e.target.checked }))} /> LSTM/MLP</label>
        </div>
      </div>

      <div style={{ marginTop: 12 }}>
        <h3>What-if Controls</h3>
  <div style={{ display: 'flex', gap: 12 }}>
          <div>
            <label>Margin reduction</label>
            <br />
            <input type="range" min={0} max={1} step={0.01} value={marginReduction} onChange={e => setMarginReduction(parseFloat(e.target.value))} />
            <div>{marginReduction}</div>
          </div>
          <div>
            <label>Cost change</label>
            <br />
            <input type="range" min={-0.5} max={0.5} step={0.01} value={costChange} onChange={e => setCostChange(parseFloat(e.target.value))} />
            <div>{costChange}</div>
          </div>
          <div>
            <label>Adoption</label>
            <br />
            <input type="range" min={0} max={1} step={0.01} value={adoption} onChange={e => setAdoption(parseFloat(e.target.value))} />
            <div>{adoption}</div>
          </div>
          <div>
            <label>Premium</label>
            <br />
            <input type="range" min={0} max={0.2} step={0.01} value={premium} onChange={e => setPremium(parseFloat(e.target.value))} />
            <div>{premium}</div>
          </div>
          <div>
            <button onClick={runSim}>Run simulation</button>
          </div>
          <div style={{ marginLeft: 12 }}>
            <label><input type='checkbox' checked={overlayForecast} onChange={e => setOverlayForecast(e.target.checked)} /> Overlay forecast on price chart</label>
          </div>
          <div style={{ marginLeft: 12 }}>
            <button onClick={() => {
              // CSV download of last simulation
              if (!simData) return alert('Run a simulation first');
              const recs = simData.priceTraces ? simData.priceTraces[0].x.map((d,i) => ({ date: simData.priceTraces[0].x[i], base: simData.priceTraces[0].y[i], scenario: simData.priceTraces[2]?.y[i] })) : [];
              const csv = ['date,base,scenario', ...recs.map(r => `${r.date},${r.base},${r.scenario || ''}`)].join('\n');
              const blob = new Blob([csv], { type: 'text/csv' });
              const a = document.createElement('a');
              a.href = URL.createObjectURL(blob);
              a.download = `${district}_${crop}_simulation.csv`;
              a.click();
            }}>Download CSV</button>
          </div>
        </div>
      </div>

      <div style={{ marginTop: 20 }}>
        {simData?.priceTraces && (
          <Plot data={(
            overlayForecast && preds?.ensemble ? [
              ...simData.priceTraces,
              { x: Array.from({ length: preds.ensemble.length }, (_, i) => simData.priceTraces[0].x[simData.priceTraces[0].x.length - 1] + ' + ' + (i+1)), y: preds.ensemble, mode: 'lines+markers', name: 'Ensemble forecast' }
            ] : simData.priceTraces
          )} layout={{ title: `${crop} prices — ${district}` }} style={{ width: '100%' }} />
        )}

        <div style={{ display: 'flex', gap: 12, marginTop: 8 }}>
          {simData?.histTrace && (
            <div style={{ flex: 1 }}>
              <h4>Price distribution</h4>
              <Plot data={[simData.histTrace]} layout={{ bargap: 0.1 }} style={{ width: '100%' }} />
            </div>
          )}

          {simData?.kpiTraces && (
            <div style={{ flex: 1 }}>
              <h4>KPIs (Base vs Scenario)</h4>
              <Plot data={simData.kpiTraces} layout={{ barmode: 'group' }} style={{ width: '100%' }} />
            </div>
          )}
        </div>

        {simData?.cumRevProf && (
          <div style={{ marginTop: 12 }}>
            <h4>Cumulative revenue & profit</h4>
            <Plot data={[
              { x: simData.cumRevProf.x, y: simData.cumRevProf.cumRevBase, name: 'CumRev Base', type: 'scatter' },
              { x: simData.cumRevProf.x, y: simData.cumRevProf.cumRevDirect, name: 'CumRev Scenario', type: 'scatter' },
              { x: simData.cumRevProf.x, y: simData.cumRevProf.cumProfitBase, name: 'CumProfit Base', type: 'scatter' },
              { x: simData.cumRevProf.x, y: simData.cumRevProf.cumProfitDirect, name: 'CumProfit Scenario', type: 'scatter' }
            ]} layout={{ height: 360 }} style={{ width: '100%' }} />
          </div>
        )}

        {simData?.profitByCrop && (
          <div style={{ marginTop: 12 }}>
            <h4>Profit by crop (scenario)</h4>
            <Plot data={[{ type: 'sunburst', labels: Object.keys(simData.profitByCrop), parents: Array(Object.keys(simData.profitByCrop).length).fill(''), values: Object.values(simData.profitByCrop) }]} layout={{ height: 360 }} style={{ width: '100%' }} />
          </div>
        )}

        {preds?.predictions && (
          <div style={{ marginTop: 12 }}>
            <h3>Model predictions</h3>
            <pre style={{ maxHeight: 300, overflow: 'auto' }}>{JSON.stringify(preds, null, 2)}</pre>
            {preds.ensemble && (
              <Plot data={[{ x: Array.from({ length: preds.ensemble.length }, (_, i) => i + 1), y: preds.ensemble, mode: 'lines+markers', name: 'Ensemble' }]} layout={{ title: 'Ensemble forecast' }} style={{ width: '100%' }} />
            )}
          </div>
        )}
      </div>
    </div>
  );
}
