import { describe, expect, it } from 'vitest'
import { money, moneyShort, signedPct } from '../format.js'
import { readableError } from '../api.js'
import { shapRows } from '../components/ShapChart.jsx'
import { binOf, quantileBreaks } from '../pages/MapPage.jsx'

describe('number formatting', () => {
  it('formats dollars', () => {
    expect(money(624700)).toBe('$624,700')
    expect(moneyShort(624700)).toBe('$625K')
    expect(moneyShort(1250000)).toBe('$1.25M')
    expect(moneyShort(2000000)).toBe('$2M')
  })
  it('adds a sign to percentages', () => {
    expect(signedPct(10.46)).toBe('+10.5%')
    expect(signedPct(-2.1)).toBe('−2.1%')
  })
})

describe('API error messages', () => {
  it('turns a FastAPI 422 list into readable text', () => {
    const body = { detail: [
      { loc: ['body', 'grade'], msg: 'Input should be less than or equal to 13' },
      { loc: ['body'], msg: 'Value error, sqft_basement must be smaller than sqft_living' },
    ] }
    expect(readableError(422, body)).toBe(
      'grade: Input should be less than or equal to 13; sqft_basement must be smaller than sqft_living')
  })
  it('passes plain messages through', () => {
    expect(readableError(503, { detail: 'Models are still loading' })).toBe('Models are still loading')
    expect(readableError(500, null)).toBe('Request failed (HTTP 500)')
  })
})

describe('SHAP rows', () => {
  it('effects multiply from the baseline to the prediction', () => {
    const rows = shapRows([{ feature: 'a', effect_pct: 10 }, { feature: 'b', effect_pct: -50 }], 100)
    expect(rows.map((r) => r.direction)).toEqual(['up', 'down'])
    expect(rows[1].priceAfter).toBeCloseTo(55)
  })
})

describe('map colour bins', () => {
  it('splits values into 5 equal-count bins', () => {
    const v = Array.from({ length: 30 }, (_, i) => i)
    const breaks = quantileBreaks(v)
    expect(breaks).toHaveLength(4)
    expect(binOf(0, breaks)).toBe(0)
    expect(binOf(29, breaks)).toBe(4)
  })
})
