export const ColourKey = () => (
  <ul className="key" aria-label="Colours">
    <li>
      <i className="dot only" />
      Only our model found it
    </li>
    <li>
      <i className="dot both" />
      PCA found it too
    </li>
    <li>
      <i className="dot real" />
      Real, catalogued object
    </li>
    <li>
      <i className="dot missed" />
      Our search missed it
    </li>
  </ul>
);
