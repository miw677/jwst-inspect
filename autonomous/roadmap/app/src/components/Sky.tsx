// A faint star field and haze behind the page: fixed, non-interactive, drawn only with CSS (see .sky in styles.css).
export function Sky() {
  return (
    <div className="sky" aria-hidden="true">
      <div className="haze" />
      <div className="stars a" />
      <div className="stars b" />
      <div className="stars c" />
    </div>
  );
}
