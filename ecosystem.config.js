module.exports = {
  apps: [{
    name: 'rust-asr-server',
    script: './target/release/rust-asr-server',
    cwd: '/slurm-share/aivo/rust-asr-server',
    env: {
      RUST_LOG: 'error',
      SHERPA_SKIP_CHECKSUM: '1',
      LD_LIBRARY_PATH: '/slurm-share/aivo/rust-asr-server/target/release'
    },
    autorestart: true,
    watch: false,
    max_restarts: 10,
    restart_delay: 5000
  }]
};
