---
layout: coffee-index
permalink: /coffee/
title: coffee
nav: true
nav_order: 4
description: I usually brew with a V60. These are my own impressions, and the ratings reflect how much I enjoyed each coffee.
---

{% assign entries = site.brews | sort: 'date' | reverse %}

<div class="brew-list">
  <form class="brew-filters" aria-label="Filter coffees" hidden>
    <label>Tasting note <select name="note"><option value="">All notes</option></select></label>
    <label>Roast <select name="roast"><option value="">All roasts</option></select></label>
    <label>Process <select name="process"><option value="">All processes</option></select></label>
    <button type="reset" hidden>Clear filters</button>
  </form>
  <p class="brew-status" role="status"></p>
  {% for entry in entries %}
    <a class="brew-link" href="{{ entry.url | relative_url }}" data-roast="{{ entry.roast | escape }}" data-process="{{ entry.process | escape }}">
      {% if entry.package_image %}
        <img src="{{ entry.package_image | relative_url }}" alt="" loading="lazy">
      {% endif %}
      <span class="brew-summary">
        <time datetime="{{ entry.date | date: '%F' }}">{{ entry.date | date: '%-d %B %Y' }}</time>
        <strong>{{ entry.title | escape }}</strong>
        <span>{{ entry.roaster | escape }}{% if entry.roast %} · <span class="brew-roast" data-roast="{{ entry.roast | slugify }}">{{ entry.roast | escape }} roast</span>{% endif %}{% if entry.process %} · {{ entry.process | escape }}{% endif %}</span>
        {% if entry.summary %}<span class="brew-excerpt">{{ entry.summary | escape }}</span>{% endif %}
        {% if entry.notes %}
          <span class="sr-only">Roaster’s tasting notes</span>
          {% include brew-tags.liquid notes=entry.notes %}
        {% endif %}
      </span>
      <span class="brew-end">
        {% if entry.rating %}<span aria-label="Enjoyment {{ entry.rating }} out of 5">{{ entry.rating }} <small>/ 5</small></span>{% endif %}
        <span aria-hidden="true">→</span>
      </span>
    </a>
  {% endfor %}
</div>
<script src="{{ '/assets/js/coffee-journal.js' | relative_url }}" defer></script>
