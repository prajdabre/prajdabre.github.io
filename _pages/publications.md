---
layout: page
permalink: /publications/
title: publications
description: <span class='star'>*</span> denotes equal contribution
years: [2026, 2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2016, 2015, 2014, 2013, 2012]
nav: true
nav_order: 1
---
<!-- _pages/publications.md -->

An up-to-date list is available on [Google Scholar](https://scholar.google.com/citations?user=x91u618AAAAJ).

<section
  id="rg-root"
  class="rg-card"
  data-graph-url="{{ '/assets/data/research_graph.json' | relative_url }}?v={{ site.time | date: '%s' }}"
  aria-label="Interactive research keyword map"
>
  <div class="rg-header">
    <div class="rg-title-group">
      <h2 class="rg-title">Research Map</h2>
      <span id="rg-status" class="rg-status">Loading map...</span>
    </div>
    <div class="rg-controls">
      <button type="button" id="rg-toggle-papers" class="rg-ctrl-btn active" aria-pressed="true" title="Show/hide publications">
        <span class="rg-legend-dot rg-dot-paper"></span>Papers
      </button>
      <button type="button" id="rg-toggle-talks" class="rg-ctrl-btn active" aria-pressed="true" title="Show/hide talks and tutorials">
        <span class="rg-legend-dot rg-dot-talk"></span>Talks
      </button>
      <button type="button" id="rg-toggle-recent" class="rg-ctrl-btn" aria-pressed="false" title="Show only 2024–2026 items">
        2024–2026
      </button>
      <button type="button" id="rg-reset" class="rg-ctrl-btn" title="Reset map and view">Reset</button>
    </div>
  </div>

  <div id="rg-canvas-wrap" class="rg-canvas-wrap">
    <canvas id="rg-canvas" role="img" aria-label="Interactive research keyword constellation linked to publications and talks"></canvas>
    <div id="rg-tooltip" class="rg-tooltip" hidden></div>
    <div class="rg-canvas-actions">
      <button type="button" id="rg-zoom-out" class="rg-icon-btn" title="Zoom out" aria-label="Zoom out">&minus;</button>
      <span id="rg-zoom-level" class="rg-zoom-level">100%</span>
      <button type="button" id="rg-zoom-in" class="rg-icon-btn" title="Zoom in" aria-label="Zoom in">+</button>
    </div>
  </div>

  <div id="rg-detail" class="rg-detail" hidden aria-live="polite"></div>

  <div id="rg-item-panel" class="rg-item-panel" hidden></div>

  <div class="rg-chips-bar">
    <div id="rg-keyword-chips" class="rg-chips-wrap" role="group" aria-label="Select research areas"></div>
    <div class="rg-hint-row">Click any keyword bubble or chip to expand its papers &amp; talks · Select 2+ to highlight shared work · Drag to pan · Ctrl/Cmd+scroll to zoom</div>
  </div>
</section>

<script defer src="{{ '/assets/js/research_graph.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>

<div class="pub-controls" role="search" aria-label="Filter publications">
  <div class="pub-search-wrap">
    <i class="fas fa-search pub-search-icon" aria-hidden="true"></i>
    <input
      type="search"
      id="pub-search-input"
      class="pub-search-input"
      placeholder="Search by title, author, venue, or year... (press /)"
      aria-label="Search publications"
      autocomplete="off"
    />
    <button
      type="button"
      id="pub-search-clear"
      class="pub-search-clear"
      title="Clear search"
      aria-label="Clear search"
      hidden
    >&times;</button>
  </div>

  <div class="pub-filter-row">
    <div class="pub-year-pills" role="group" aria-label="Filter by year">
      <button type="button" class="pub-year-pill active" data-year="all" aria-pressed="true">All</button>
      {%- for y in page.years %}
      <button type="button" class="pub-year-pill" data-year="{{y}}" aria-pressed="false">{{y}}</button>
      {%- endfor %}
    </div>
    <span id="pub-result-count" class="pub-result-count" aria-live="polite"></span>
  </div>
</div>

<div id="pub-empty-state" class="pub-empty-state" hidden>
  <p>No publications matched your filter.</p>
  <button type="button" id="pub-empty-reset" class="pub-reset-btn">Clear filters</button>
</div>

<div class="publications">

{%- for y in page.years %}
  <h2 class="year">{{y}}</h2>
  {% bibliography -f papers -q @*[year={{y}}]* %}
{% endfor %}

</div>

<script defer src="{{ '/assets/js/publications_search.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
