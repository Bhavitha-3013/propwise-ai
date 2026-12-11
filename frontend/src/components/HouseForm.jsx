import { CONDITIONS, GRADES, VIEWS } from '../houseOptions.js'
import { moneyShort } from '../format.js'

// A controlled form: the parent owns the `house` object, this component edits it.
function NumberField({ label, name, house, onChange, step = 1, min, max }) {
  return (
    <label className="field">
      {label}
      <input
        type="number" name={name} step={step} min={min} max={max} required
        value={house[name]}
        onChange={(e) => onChange({ ...house, [name]: e.target.value === '' ? '' : Number(e.target.value) })}
      />
    </label>
  )
}

function SelectField({ label, name, house, onChange, options }) {
  return (
    <label className="field">
      {label}
      <select value={house[name]} onChange={(e) => onChange({ ...house, [name]: Number(e.target.value) })}>
        {Object.entries(options).map(([v, text]) => (
          <option key={v} value={v}>{v} · {text}</option>
        ))}
      </select>
    </label>
  )
}

export default function HouseForm({ house, onChange, zipcodes, onSubmit, busy, submitLabel = 'Estimate price' }) {
  const p = { house, onChange }
  return (
    <form className="form" onSubmit={(e) => { e.preventDefault(); onSubmit() }}>
      <fieldset className="form-section">
        <legend><span className="sec-num">1</span>Location</legend>
        <label className="field">
          Zip code (neighbourhood)
          <select value={house.zipcode} onChange={(e) => onChange({ ...house, zipcode: e.target.value })}>
            {(zipcodes ?? [{ zipcode: house.zipcode }]).map((z) => (
              <option key={z.zipcode} value={z.zipcode}>
                {z.zipcode}{z.median_price ? ` · typical ${moneyShort(z.median_price)}` : ''}
              </option>
            ))}
          </select>
          <span className="hint">Latitude, longitude and neighbour sizes are filled in from the zip code.</span>
        </label>
      </fieldset>

      <fieldset className="form-section">
        <legend><span className="sec-num">2</span>Size and layout</legend>
        <div className="form-row">
          <NumberField label="Living area (sq ft)" name="sqft_living" step={10} min={300} max={15000} {...p} />
          <NumberField label="Lot size (sq ft)" name="sqft_lot" step={100} min={500} max={2000000} {...p} />
        </div>
        <div className="form-row three">
          <NumberField label="Bedrooms" name="bedrooms" min={1} max={15} {...p} />
          <NumberField label="Bathrooms" name="bathrooms" step={0.25} min={0.5} max={10} {...p} />
          <NumberField label="Floors" name="floors" step={0.5} min={1} max={3.5} {...p} />
        </div>
      </fieldset>

      <fieldset className="form-section">
        <legend><span className="sec-num">3</span>Quality and age</legend>
        <SelectField label="Build grade (quality)" name="grade" options={GRADES} {...p} />
        <div className="form-row">
          <SelectField label="Condition" name="condition" options={CONDITIONS} {...p} />
          <SelectField label="View" name="view" options={VIEWS} {...p} />
        </div>
        <NumberField label="Year built" name="yr_built" min={1900} max={2015} {...p} />
      </fieldset>

      <details className="form-section more">
        <summary>More details (basement, renovation, waterfront)</summary>
        <div className="form" style={{ marginTop: 10 }}>
          <div className="form-row">
            <NumberField label="Basement (sq ft, part of living area)" name="sqft_basement" step={10} min={0} max={5000} {...p} />
            <NumberField label="Year renovated (0 = never)" name="yr_renovated" min={0} max={2015} {...p} />
          </div>
          <label className="check">
            <input type="checkbox" checked={house.waterfront} onChange={(e) => onChange({ ...house, waterfront: e.target.checked })} />
            Waterfront property
          </label>
        </div>
      </details>
      <button className="btn lg block" type="submit" disabled={busy}>{busy ? 'Working…' : submitLabel}</button>
    </form>
  )
}
