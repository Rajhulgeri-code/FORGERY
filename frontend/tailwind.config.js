/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'system-ui', 'sans-serif'],
        serif: ['"Instrument Serif"', 'Georgia', 'serif'],
        mono: ['"JetBrains Mono"', 'monospace'],
      },
      colors: {
        forest: {
          50: '#EEF5F1',
          100: '#D6E7DF',
          600: '#1B5E48',
          700: '#144535',
          800: '#0E3327',
        },
        alabaster: '#F6F7F4',
      },
    },
  },
  plugins: [],
}
