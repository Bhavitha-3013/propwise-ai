// Defaults and choices for the house form (same example as the API docs).
export const EXAMPLE_HOUSE = {
  bedrooms: 3, bathrooms: 2.25, sqft_living: 2000, sqft_lot: 6000, floors: 2,
  waterfront: false, view: 0, condition: 3, grade: 8, sqft_basement: 0,
  yr_built: 1995, yr_renovated: 0, zipcode: '98052',
}

// King County building grade (build quality and finish)
export const GRADES = {
  3: 'Poor', 4: 'Low', 5: 'Fair', 6: 'Low average', 7: 'Average', 8: 'Good',
  9: 'Better', 10: 'Very good', 11: 'Excellent', 12: 'Luxury', 13: 'Mansion',
}
export const CONDITIONS = { 1: 'Poor', 2: 'Fair', 3: 'Average', 4: 'Good', 5: 'Very good' }
export const VIEWS = { 0: 'None', 1: 'Fair', 2: 'Average', 3: 'Good', 4: 'Excellent' }
