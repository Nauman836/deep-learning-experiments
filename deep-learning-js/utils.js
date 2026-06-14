 export default function getRandomIntInclusive(min, max, decimals = 4) {
  min = Math.ceil(min);
  max = Math.floor(max);
  return roundToDecimal(Math.random() * (max - min + 1) + min, decimals);
}

function roundToDecimal(num, decimals) {
  const factor = Math.pow(10, decimals);
  return Math.round(num * factor) / factor;
}