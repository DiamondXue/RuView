(function () {
  if (!window.mermaid) return;

  var style = getComputedStyle(document.documentElement);
  var ink = style.getPropertyValue('--ink').trim();
  var rule = style.getPropertyValue('--rule').trim();
  var muted = style.getPropertyValue('--muted').trim();
  var bg2 = style.getPropertyValue('--bg2').trim();

  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'loose',
    theme: 'base',
    fontFamily: '"PingFang SC","Hiragino Sans GB","Microsoft YaHei",system-ui,sans-serif',
    themeVariables: {
      fontSize: '14px',
      primaryColor: bg2,
      primaryTextColor: ink,
      primaryBorderColor: rule,
      secondaryColor: bg2,
      tertiaryColor: bg2,
      lineColor: muted,
      textColor: ink,
      mainBkg: bg2,
      nodeBorder: rule,
      clusterBkg: bg2,
      edgeLabelBackground: bg2
    },
    flowchart: {
      curve: 'linear',
      padding: 14,
      nodeSpacing: 44,
      rankSpacing: 40,
      useMaxWidth: true,
      htmlLabels: true
    }
  });

  mermaid.run({ querySelector: '.mermaid' }).catch(function () {});
})();
