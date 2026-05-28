/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        organic:    { DEFAULT: '#2d6a4f', light: '#52b788', dark: '#1b4332' },
        recyclable: { DEFAULT: '#e76f00', light: '#f4a261', dark: '#b85400' },
        general:    { DEFAULT: '#495057', light: '#868e96', dark: '#212529' },
        surface:    { DEFAULT: '#0e1420', 2: '#141c2e', 3: '#1a2540' },
        accent:     { DEFAULT: '#00d4ff', 2: '#00ff9d' },
      },
      fontFamily: {
        display: ['"Syne"', 'sans-serif'],
        mono:    ['"JetBrains Mono"', 'monospace'],
        body:    ['"DM Sans"', 'sans-serif'],
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4,0,0.6,1) infinite',
        'scan':       'scan 2s ease-in-out infinite',
        'float':      'float 4s ease-in-out infinite',
      },
      keyframes: {
        scan: {
          '0%, 100%': { transform: 'translateY(0%)' },
          '50%':      { transform: 'translateY(100%)' },
        },
        float: {
          '0%, 100%': { transform: 'translateY(0px)' },
          '50%':      { transform: 'translateY(-10px)' },
        },
      },
    },
  },
  plugins: [],
}
